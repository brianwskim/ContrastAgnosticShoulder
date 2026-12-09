#!/usr/bin/env python3
"""Put segmentations on the voxel grid of their image when orientations differ.

Files are matched by filename. Segmentations with a matching orientation are copied unchanged.
"""
import argparse
import shutil
from pathlib import Path

import nibabel as nib
from nibabel.orientations import aff2axcodes
from nibabel.processing import resample_from_to


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--image_dir", type=Path, required=True)
    p.add_argument("-s", "--seg_dir", type=Path, required=True)
    p.add_argument("-o", "--output_dir", type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.resolve() == args.seg_dir.resolve():
        raise SystemExit("ERROR: -o must differ from -s")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for seg_path in sorted(args.seg_dir.glob("[!.]*.nii.gz")):
        image_path = args.image_dir / seg_path.name
        if not image_path.exists():
            print(f"WARNING: no image for {seg_path.name}, skipped")
            continue
        image, seg = nib.load(image_path), nib.load(seg_path)
        out = args.output_dir / seg_path.name
        old, new = aff2axcodes(seg.affine), aff2axcodes(image.affine)
        if old == new:
            shutil.copy2(seg_path, out)
        else:
            nib.save(resample_from_to(seg, image, order=0), out)
            print(f"{seg_path.name}: {''.join(old)} -> {''.join(new)}")


if __name__ == "__main__":
    main()
