# Dataset preparation

`prepare_dataset.py` splits images by subject into folds and writes one nnU-Net dataset per fold.

## 1. Convert DICOM to NIfTI

```bash
conda install -c conda-forge dcm2niix
dcm2niix -z y -o path/to/output/folder path/to/DICOM/folder
```

The DICOM folder comes last, without a flag. Check which `.nii.gz` is the image you want, e.g. in 3D Slicer.

## 2. Arrange files

```
images/                 segmentations/
  cas_0099_0000.nii.gz    cas_0099.nii.gz
  cas_0100_0000.nii.gz    cas_0100.nii.gz
```

- One flat folder each, with no subject folders. Hidden files (e.g. `._cas_0099_0000.nii.gz`) are ignored.
- Each image name ends in the four-digit image ID and `_0000` (`cas_0099_0000.nii.gz`). Its segmentation has the same name
  without `_0000` (`cas_0099.nii.gz`). Images without `_0000` are also accepted and then need a segmentation of the same name.
  Images without a segmentation are skipped, and the number of pairs is reported.
- If image and segmentation orientations differ, run `util/align_affines.py` first.

## 3. Metadata

An `.xlsx` or `.csv` with one row per image and these columns (others are ignored; the header row may sit below a
summary row):

| Column | Content |
|---|---|
| `ID` | Image ID, matching the number in the filename (`99` or `0099`) |
| `Subject` | Subject ID; every image of a subject has the same value |
| `Sequence` | e.g. `T1_WATER_GRE_SAG`, `PD_FS_TSE_COR`, `CT_HIGH_BONE_TRA`; used only for the per-contrast counts |

IDs must be whole numbers of up to four digits and are padded with zeros (`13` becomes `0013`). See
`metadata_example.csv`. Rows without an image are ignored. Do not commit real metadata.

## 4. Run

```bash
python dataset_preparation/prepare_dataset.py -i images -s segmentations -m metadata.xlsx -o "$nnUNet_raw" --test_run y
python dataset_preparation/prepare_dataset.py -i images -s segmentations -m metadata.xlsx -o "$nnUNet_raw"
```

Run `source util/env.sh` first (see the main [README](../README.md#nnu-net-folders)). The output folder (`-o`) must be
`$nnUNet_raw`, so that the preprocessing and training scripts find the datasets. If you write the datasets anywhere
else, set `nnUNet_raw` in `util/env.sh` to that folder.

| Option | Default | |
|---|---|---|
| `-o` | | Output folder: `$nnUNet_raw`, the folder that will contain `Dataset000_ShoulderFold1` etc. |
| `-k` | 3 | Number of folds |
| `-d` | 0 | nnU-Net dataset IDs: one per fold (`-d 4 7 8`), or a start that later folds count up from |
| `-c` | | JSON of the fold 1 split (`{"test": ["0017", ...]}`) instead of a new random split |
| `--test_run` | `n` | `y` checks the inputs and prints the folds without writing anything |

Output with the defaults:

```
Dataset000_ShoulderFold1/   imagesTr labelsTr imagesTs labelsTs dataset.json split_dataset.json
Dataset001_ShoulderFold2/
Dataset002_ShoulderFold3/
```

`split_dataset.json` lists each fold's training and test subjects.

## How folds are made

All images of a subject stay in either the training or the test set of a fold.

1. Fold 1: `train_test_split` of the sorted subject IDs (`test_size=0.33`, seed 0), or the test subjects in `-c`.
2. Folds 2 to k: the same with seeds 1 to k-1. Fold 1 test subjects drawn into a test set are swapped for
   training subjects, so no test set overlaps fold 1's. Folds 2 to k can share test subjects with each other.

A warning is printed when a test set has fewer than 20 images of a contrast.

The published folds are recreated only from the original 778 images of 255 subjects. Folds 2 to k depend on the
full subject list, so with fewer or more subjects they differ even when `-c` fixes fold 1.
