# Dataset preparation

`prepare_dataset.py` turns flat folders of NIfTI files into one nnU-Net dataset per cross-validation fold.

## Inputs

```
images/                 segmentations/
  cas_0001.nii.gz         cas_0001.nii.gz
  cas_0002.nii.gz         cas_0002.nii.gz
```

- All files are `.nii.gz`, with no subject folders.
- A segmentation has exactly the same filename as its image and lies on the same voxel grid.
  If orientations differ, run `util/align_affines.py` first.
- Label values are listed in `labels.json`. Use `--labels` for other structures.

## Metadata CSV

One row per image, with these column names (extra columns are ignored):

| Column | Meaning |
|---|---|
| `filename` | Image filename, including `.nii.gz` |
| `subject_id` | Four-digit number with leading zeros, e.g. `0013`. Every image of a subject must have the same value |
| `contrast` | Contrast or modality, e.g. `T1w`, `T2w`, `PDw`, `Iw`, `Fat`, `Water`, `CT` |

```
filename,subject_id,contrast
cas_0001.nii.gz,0001,T1w
cas_0002.nii.gz,0001,T2w
cas_0003.nii.gz,0002,CT
```

See `metadata_example.csv`. Contrasts are case-sensitive: `T1w` and `t1w` are different. Subject IDs are always
read as four digits, so leading zeros stripped by spreadsheet software are restored (`13` becomes `0013`). The script
stops on any other subject ID (letters, decimals, more than four digits), empty cells, duplicate filenames, missing images or segmentations, and images without a row.

Use de-identified subject IDs, and do not commit real metadata.

## Usage

```bash
python dataset_preparation/prepare_dataset.py \
    -i images -s segmentations -m metadata.csv -o "$nnUNet_raw" -k 3
```

Add `--dry_run` to check the inputs and see the split first. `-h` lists all options.

## Output

With the defaults (`-k 3`, `-d 1`):

```
Dataset001_ShoulderFold1/   imagesTr labelsTr imagesTs labelsTs dataset.json
Dataset002_ShoulderFold2/
Dataset003_ShoulderFold3/
splits_ShoulderFold.json    test subjects of each fold
```

Folds are numbered from 1. If dataset IDs 1 to 3 are taken, choose others with `-d`: one ID per fold (`-d 1 3 4`), or a
single starting ID (`-d 20` gives 20, 21, 22).

Every fold is stored in full; use `--symlink` to save disk space.

## How the split works

In every fold, all images of a subject are either in the training or the test set.

| `--method` | Procedure |
|---|---|
| `study` (default) | Recreates the published folds. Fold 1 is a random 2:1 split of the sorted subject IDs (`train_test_split`, `test_size=0.33`, seed 0). Folds 2 and 3 repeat this with seeds 1 and 2, swapping fold 1 test subjects for training subjects. Folds 2 and 3 can share test subjects, some subjects may never be tested, and contrasts are not stratified |
| `stratified` | `StratifiedGroupKFold`: balances contrasts across folds, and tests every subject exactly once |

`study` gives the published folds only with the original subject list and IDs.
A warning is printed if a test set has fewer than 20 images of a contrast (`--min_per_contrast`). Keep the
scikit-learn version fixed, since assignments can change between versions.

### Reusing a split

`--splits splits.json` uses predefined test subjects, listed from fold 1 onwards; all other subjects are used for training:

```json
[{"test": ["0001", "0004"]}, {"test": ["0002"]}, {"test": ["0003"]}]
```
