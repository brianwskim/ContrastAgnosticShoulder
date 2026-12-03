#!/usr/bin/env python3
"""Build one nnU-Net dataset per cross-validation fold from flat folders of NIfTI files.

Subjects are never shared between the training and test set of a fold. See README.md.
"""
import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold, train_test_split

EXT = ".nii.gz"
COLUMNS = ("filename", "subject_id", "contrast")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--image_dir", type=Path, required=True, help="flat folder of images (.nii.gz)")
    p.add_argument("-s", "--seg_dir", type=Path, required=True,
                   help="flat folder of segmentations, named identically to their images")
    p.add_argument("-m", "--metadata", type=Path, required=True, help="CSV: filename, subject_id, contrast")
    p.add_argument("-o", "--output_dir", type=Path, required=True, help="usually $nnUNet_raw")
    p.add_argument("-k", "--folds", type=int, default=3, help="number of folds (default: 3)")
    p.add_argument("-d", "--dataset_id", type=int, nargs="+", default=[1],
                   help="nnU-Net dataset ID of each fold, e.g. 1 3 4; a single ID is used for fold 1 and "
                        "later folds count up (default: 1)")
    p.add_argument("-n", "--name", default="ShoulderFold", help="dataset name prefix (default: ShoulderFold)")
    p.add_argument("--method", choices=("study", "stratified"), default="study",
                   help="study: recreate the published folds (default); "
                        "stratified: subject-level k-fold balanced by contrast. See README.md")
    p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    p.add_argument("--min_per_contrast", type=int, default=20,
                   help="warn if a test set has fewer images of any contrast (default: 20)")
    p.add_argument("--labels", type=Path, default=Path(__file__).with_name("labels.json"),
                   help="JSON of label name -> integer (default: labels.json beside this script)")
    p.add_argument("--splits", type=Path,
                   help="JSON with predefined test subjects per fold; replaces --method and -k")
    p.add_argument("--symlink", action="store_true", help="symlink files instead of copying them")
    p.add_argument("--dry_run", action="store_true", help="check inputs and print the split; write nothing")
    return p.parse_args()


def nifti_names(folder):
    if not folder.is_dir():
        raise SystemExit(f"ERROR: {folder} is not a directory")
    return {f.name for f in folder.iterdir() if f.name.endswith(EXT) and not f.name.startswith(".")}


def fail_if(items, message):
    if items:
        items = sorted(items)
        shown = "\n  ".join(items[:10]) + ("\n  ..." if len(items) > 10 else "")
        raise SystemExit(f"ERROR: {len(items)} {message}:\n  {shown}")


def subject_id(value):
    """Four-digit subject ID with leading zeros, restoring any that a spreadsheet stripped (13 -> 0013)."""
    value = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,4}", value):
        raise ValueError(f"'{value}'")
    return value.zfill(4)


def subject_ids(values, source):
    """Convert all IDs, or stop and list the invalid ones."""
    ids, bad = [], set()
    for value in values:
        try:
            ids.append(subject_id(value))
        except ValueError as e:
            bad.add(str(e))
    fail_if(bad, f"subject IDs in {source} are not numbers of at most four digits (expected e.g. 0013)")
    return ids


def load_metadata(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"ERROR: {path} is missing column(s): {', '.join(missing)}")
        rows = [{c: (r[c] or "").strip() for c in COLUMNS} for r in reader]
    fail_if([f"line {i}: {r}" for i, r in enumerate(rows, 2) if not all(r.values())], "rows with empty cells")
    fail_if([f for f, n in Counter(r["filename"] for r in rows).items() if n > 1], "duplicated filenames")
    for r, s in zip(rows, subject_ids([r["subject_id"] for r in rows], path)):
        r["subject_id"] = s
    return sorted(rows, key=lambda r: r["filename"])  # fixed order, so the seed is reproducible


def case_id(filename):
    """Case name: filename without the extension or a trailing _0000 channel suffix."""
    return re.sub(r"_0000$", "", filename[:-len(EXT)])


def stratified_splits(rows, k, seed):
    subjects = [r["subject_id"] for r in rows]
    if not 2 <= k <= len(set(subjects)):
        raise SystemExit(f"ERROR: -k must be between 2 and the number of subjects ({len(set(subjects))})")
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [{subjects[i] for i in test}
            for _, test in cv.split(rows, [r["contrast"] for r in rows], groups=subjects)]


def study_splits(rows, k, seed):
    """Published folds: one random 2:1 subject split per fold (seed, seed + 1, ...).

    Later folds swap out any test subject of the first fold, but may share test subjects with each other.
    """
    subjects = sorted({r["subject_id"] for r in rows})
    if k < 1:
        raise SystemExit("ERROR: -k must be at least 1")
    first = set(train_test_split(subjects, test_size=0.33, random_state=seed)[1])
    splits = [first]
    for i in range(1, k):
        train, test = train_test_split(subjects, test_size=0.33, random_state=seed + i)
        overlap = first & set(test)
        eligible = [s for s in train if s not in first]
        if len(eligible) < len(overlap):
            raise SystemExit(f"ERROR: too few subjects to build fold {i + 1}")
        splits.append((set(test) - overlap) | set(eligible[:len(overlap)]))
    return splits


def load_splits(path, rows):
    splits = [set(subject_ids(fold["test"], path)) for fold in json.loads(path.read_text())]
    known = {r["subject_id"] for r in rows}
    for i, test in enumerate(splits, 1):
        fail_if(test - known, f"fold {i} test subjects not in the metadata")
        if not test or test == known:
            raise SystemExit(f"ERROR: fold {i} has an empty training or test set")
    return splits


def report(fold, train, test, contrasts, minimum):
    def describe(rows):
        return f"{len({r['subject_id'] for r in rows})} subjects, {len(rows)} images"
    print(f"\nFold {fold}: train {describe(train)} | test {describe(test)}")
    n_train, n_test = (Counter(r["contrast"] for r in x) for x in (train, test))
    for c in contrasts:
        low = f"  WARNING: fewer than {minimum} test images" if n_test[c] < minimum else ""
        print(f"  {c:<16} train {n_train[c]:>4} | test {n_test[c]:>4}{low}")


def write_dataset(folder, train, test, args, labels):
    def place(src, dst):
        os.symlink(src.resolve(), dst) if args.symlink else shutil.copy2(src, dst)

    for suffix, rows in (("Tr", train), ("Ts", test)):
        images, segs = folder / f"images{suffix}", folder / f"labels{suffix}"
        images.mkdir(parents=True)
        segs.mkdir()
        for r in rows:
            case = case_id(r["filename"])
            place(args.image_dir / r["filename"], images / f"{case}_0000{EXT}")
            place(args.seg_dir / r["filename"], segs / f"{case}{EXT}")
    # "MRI" selects z-score normalisation; it was used for every image, CT included.
    dataset = {"channel_names": {"0": "MRI"}, "labels": labels, "numTraining": len(train), "file_ending": EXT}
    (folder / "dataset.json").write_text(json.dumps(dataset, indent=4) + "\n")


def main():
    args = parse_args()
    rows = load_metadata(args.metadata)
    labels = json.loads(args.labels.read_text())

    listed = {r["filename"] for r in rows}
    images = nifti_names(args.image_dir)
    fail_if(listed - images, "metadata filenames without an image")
    fail_if(images - listed, "images without a metadata row")
    fail_if(listed - nifti_names(args.seg_dir), "images without a segmentation")
    fail_if([c for c, n in Counter(case_id(f) for f in listed).items() if n > 1], "case names that are not unique")

    if args.splits:
        splits = load_splits(args.splits, rows)
    else:
        splits = {"stratified": stratified_splits, "study": study_splits}[args.method](rows, args.folds, args.seed)
    ids = args.dataset_id
    if len(ids) == 1:
        ids = [ids[0] + i for i in range(len(splits))]
    if len(ids) != len(splits) or len(set(ids)) != len(ids):
        raise SystemExit(f"ERROR: -d needs one ID, or a different ID for each of the {len(splits)} folds")
    if min(ids) < 1 or max(ids) > 999:
        raise SystemExit("ERROR: nnU-Net dataset IDs must lie between 1 and 999")
    folders = [args.output_dir / f"Dataset{d:03d}_{args.name}{fold}" for fold, d in enumerate(ids, 1)]
    if not args.dry_run:
        fail_if([str(f) for f in folders if f.exists()], "output folders that already exist")

    contrasts = sorted({r["contrast"] for r in rows})
    for fold, (folder, test_subjects) in enumerate(zip(folders, splits), 1):
        train = [r for r in rows if r["subject_id"] not in test_subjects]
        test = [r for r in rows if r["subject_id"] in test_subjects]
        report(fold, train, test, contrasts, args.min_per_contrast)
        if not args.dry_run:
            write_dataset(folder, train, test, args, labels)
            print(f"  -> {folder}")

    if not args.dry_run:
        out = args.output_dir / f"splits_{args.name}.json"
        out.write_text(json.dumps([{"test": sorted(s)} for s in splits], indent=2) + "\n")
        print(f"\nSplit saved to {out} (reuse with --splits)")


if __name__ == "__main__":
    main()
