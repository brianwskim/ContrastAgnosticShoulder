#!/usr/bin/env python3
"""Split images by subject into k folds and write one nnU-Net dataset per fold.

Fold 1 is a random 2:1 subject split (train_test_split, seed 0), or is read from a JSON with -c.
Folds 2..k repeat the split with seeds 1..k-1; any fold 1 test subject drawn into their test set is swapped
for a training subject, so no later test set overlaps fold 1's. See README.md.
"""
import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

EXT = ".nii.gz"
TEST_SIZE = 0.33
MIN_TEST_PER_CONTRAST = 20
NAME = "ShoulderFold"
LABELS = {
    "background": 0, "supraspinatus": 1, "subscapularis": 2, "infraspinatus": 3, "teres minor": 4,
    "deltoid": 5, "teres major": 6, "scapula": 7, "clavicle": 8, "humerus": 9, "triceps brachii": 10,
    "upper trapezius": 11, "biceps brachii": 12,
}
COLUMNS = ("Subject", "ID", "Sequence")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--image_dir", type=Path, required=True, help="flat folder of images, e.g. cas_0099.nii.gz")
    p.add_argument("-s", "--seg_dir", type=Path, required=True, help="flat folder of segmentations, named like the images without _0000")
    p.add_argument("-m", "--metadata", type=Path, required=True,
                   help="metadata .xlsx or .csv with Subject, ID and Sequence columns")
    p.add_argument("-o", "--output_dir", type=Path, required=True, help="usually $nnUNet_raw")
    p.add_argument("-k", "--folds", type=int, default=3, help="number of folds (default: 3)")
    p.add_argument("-d", "--dataset_id", type=int, nargs="+", default=[0],
                   help="nnU-Net dataset ID of each fold (e.g. 4 7 8), or one ID that later folds count up from "
                        "(default: 0)")
    p.add_argument("-c", "--custom_split", type=Path,
                   help="JSON of the fold 1 split, with a 'test' list of subject IDs (a 'train' list is ignored)")
    p.add_argument("--test_run", choices=("y", "n"), default="n",
                   help="y: check the inputs and print the folds without writing anything (default: n)")
    return p.parse_args()


def fail_if(items, message):
    if len(items):
        items = sorted(str(x) for x in items)
        shown = "\n  ".join(items[:10]) + ("\n  ..." if len(items) > 10 else "")
        raise SystemExit(f"ERROR: {len(items)} {message}:\n  {shown}")


def four_digits(values, what):
    """IDs as four-digit text with leading zeros (13, 13.0 and '0013' all become '0013')."""
    out, bad = [], set()
    for v in values:
        text = re.sub(r"\.0+$", "", str(v).strip())  # Excel can store whole numbers as floats
        if re.fullmatch(r"[0-9]{1,4}", text):
            out.append(text.zfill(4))
        else:
            out.append(None)
            bad.add(repr(v))
    fail_if(bad, f"{what} that are not whole numbers of at most four digits")
    return out


def read_metadata(path):
    """Image ID -> (subject ID, sequence). The header row may sit below a summary row."""
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, header=None, dtype=str)
    else:
        raw = pd.read_excel(path, header=None, dtype=str)
    header = next((i for i in range(min(len(raw), 20))
                   if set(COLUMNS) <= {str(x).strip() for x in raw.iloc[i]}), None)
    if header is None:
        raise SystemExit(f"ERROR: no header row with {', '.join(COLUMNS)} in the first 20 rows of {path}")
    df = raw.iloc[header + 1:].copy()
    df.columns = [str(x).strip() for x in raw.iloc[header]]
    df = df[list(COLUMNS)].dropna(how="all")
    fail_if(df.index[df["ID"].isna() | df["Subject"].isna()] + 1, "metadata rows without an ID or Subject (row)")

    df["ID"] = four_digits(df["ID"], "image IDs in the metadata")
    df["Subject"] = four_digits(df["Subject"], "subject IDs in the metadata")
    fail_if(df.loc[df["ID"].duplicated(), "ID"].unique(), "image IDs listed more than once in the metadata")
    return {r.ID: (r.Subject, r.Sequence if isinstance(r.Sequence, str) else "") for r in df.itertuples()}


def contrast(sequence):
    """Contrast/modality of a Sequence entry such as T1_WATER_GRE_SAG, for the per-fold summary."""
    s = sequence.upper()
    if s.startswith("CT"):
        return "CT"
    for key, group in (("WATER", "Water"), ("FAT", "Fat"), ("INPHASE", "IP"), ("OUTPHASE", "OOP")):
        if s.startswith("T1") and key in s:
            return group
    for prefix, group in (("T1", "T1w"), ("T2", "T2w"), ("PD", "PDw"), ("INT", "Iw")):
        if s.startswith(prefix):
            return group
    return "Unknown"


def image_id(filename):
    """Four-digit image ID at the end of the name: cas_0099.nii.gz or cas_0099_0000.nii.gz -> 0099."""
    m = re.search(r"_(\d{4})(?:_0000)?\.nii\.gz$", filename)
    return m.group(1) if m else None


def seg_name(image_name):
    """Segmentation filename of an image: cas_0099_0000.nii.gz -> cas_0099.nii.gz."""
    return re.sub(r"(_\d{4})_0000\.nii\.gz$", r"\1" + EXT, image_name)


def find_images(image_dir, seg_dir):
    def listing(folder):
        if not folder.is_dir():
            raise SystemExit(f"ERROR: {folder} is not a folder")
        return sorted(f.name for f in folder.iterdir() if f.name.endswith(EXT) and not f.name.startswith("."))

    images, segs = listing(image_dir), set(listing(seg_dir))
    fail_if([f for f in images if image_id(f) is None], "images without a four-digit ID before .nii.gz")
    fail_if([i for i, n in Counter(map(image_id, images)).items() if n > 1], "image IDs used by more than one image")
    paired = [f for f in images if seg_name(f) in segs]
    print(f"{len(paired)} image-segmentation pairs ({len(images) - len(paired)} images without a segmentation skipped)")
    return {image_id(f): f for f in paired}


def first_fold(subjects, custom_split):
    if custom_split is None:
        return set(train_test_split(subjects, test_size=TEST_SIZE, random_state=0)[1])
    listed = json.loads(custom_split.read_text()).get("test")
    if not listed:
        raise SystemExit(f"ERROR: {custom_split} has no 'test' list")
    test = set(four_digits(listed, f"subject IDs in {custom_split}"))
    unused = test - set(subjects)
    if unused:
        print(f"WARNING: {len(unused)} fold 1 test subjects in {custom_split.name} have no images and are ignored")
    return test & set(subjects)


def later_fold(subjects, seed, fold1_test):
    train, test = train_test_split(subjects, test_size=TEST_SIZE, random_state=seed)
    overlap = fold1_test & set(test)
    eligible = [s for s in train if s not in fold1_test]
    if len(eligible) < len(overlap):
        raise SystemExit(f"ERROR: too few subjects to build the fold with seed {seed}")
    return (set(test) - overlap) | set(eligible[:len(overlap)])


def report(fold, folder, train, test, images):
    def describe(ids):
        return f"{len({images[i]['subject'] for i in ids})} subjects, {len(ids)} images"
    print(f"\nFold {fold} ({folder.name}): train {describe(train)} | test {describe(test)}")
    n_train, n_test = (Counter(images[i]["contrast"] for i in ids) for ids in (train, test))
    for c in sorted(n_train | n_test):
        low = f"  WARNING: fewer than {MIN_TEST_PER_CONTRAST} test images" if n_test[c] < MIN_TEST_PER_CONTRAST else ""
        print(f"  {c:<8} train {n_train[c]:>4} | test {n_test[c]:>4}{low}")


def write_dataset(folder, train, test, images, args, train_subjects, test_subjects):
    for suffix, ids in (("Tr", train), ("Ts", test)):
        (folder / f"images{suffix}").mkdir(parents=True)
        (folder / f"labels{suffix}").mkdir()
        for i in ids:
            name = images[i]["file"]
            case = seg_name(name)[:-len(EXT)]
            shutil.copy2(args.image_dir / name, folder / f"images{suffix}" / f"{case}_0000{EXT}")
            shutil.copy2(args.seg_dir / seg_name(name), folder / f"labels{suffix}" / f"{case}{EXT}")
    # "MRI" selects z-score normalisation, which was used for every image, CT included.
    dataset = {"channel_names": {"0": "MRI"}, "labels": LABELS, "numTraining": len(train), "file_ending": EXT}
    (folder / "dataset.json").write_text(json.dumps(dataset, indent=4) + "\n")
    split = {"train": sorted(train_subjects), "test": sorted(test_subjects)}
    (folder / "split_dataset.json").write_text(json.dumps(split, indent=2) + "\n")


def main():
    args = parse_args()
    metadata = read_metadata(args.metadata)
    files = find_images(args.image_dir, args.seg_dir)
    fail_if([files[i] for i in files if i not in metadata], "images whose ID is not in the metadata")
    images = {i: {"file": f, "subject": metadata[i][0], "contrast": contrast(metadata[i][1])} for i, f in files.items()}

    by_subject = defaultdict(list)
    for i, info in images.items():
        by_subject[info["subject"]].append(i)
    subjects = sorted(by_subject)
    print(f"{len(images)} images from {len(subjects)} subjects")
    if not 2 <= args.folds <= len(subjects):
        raise SystemExit("ERROR: -k must be at least 2 and no more than the number of subjects")

    fold1_test = first_fold(subjects, args.custom_split)
    tests = [fold1_test] + [later_fold(subjects, seed, fold1_test) for seed in range(1, args.folds)]

    ids = args.dataset_id
    if len(ids) == 1:
        ids = [ids[0] + n for n in range(args.folds)]
    if len(ids) != args.folds or len(set(ids)) != len(ids):
        raise SystemExit(f"ERROR: -d needs one ID, or a different ID for each of the {args.folds} folds")
    if min(ids) < 0 or max(ids) > 999:
        raise SystemExit("ERROR: nnU-Net dataset IDs must lie between 0 and 999")
    folders = [args.output_dir / f"Dataset{d:03d}_{NAME}{fold}" for fold, d in enumerate(ids, 1)]
    if args.test_run == "n":
        fail_if([f for f in folders if f.exists()], "output folders that already exist")

    for fold, (folder, test_subjects) in enumerate(zip(folders, tests), 1):
        train_subjects = set(subjects) - test_subjects
        test = sorted(i for s in test_subjects for i in by_subject[s])
        train = sorted(i for s in train_subjects for i in by_subject[s])
        report(fold, folder, train, test, images)
        if args.test_run == "n":
            write_dataset(folder, train, test, images, args, train_subjects, test_subjects)
    print("\nTest run: nothing written." if args.test_run == "y" else f"\nWritten to {args.output_dir}")


if __name__ == "__main__":
    main()
