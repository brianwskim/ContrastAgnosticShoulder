# Contrast-agnostic shoulder segmentation

nnU-Net code for segmenting twelve shoulder ROIs (9 muscles and 3 bones) on MRI and CT.
As of December 2026, this replicates the process for a study under review and will be updated accordingly.

| Folder | Content |
|---|---|
| `dataset_preparation` | DICOM conversion, subject-level fold split, nnU-Net format ([guide](dataset_preparation/README.md)) |
| `preprocessing` | Planning and preprocessing |
| `training` | 3D ResEncUNet (primary), 2D ResEncUNet, standard 3D U-Net |
| `inference` | Prediction from a trained model folder |
| `util` | nnU-Net paths (`env.sh`), segmentation alignment (`align_affines.py`) |

## Setup

Training needs a CUDA GPU (the ResEnc L plans target 24 GB). Install [Miniconda](https://www.anaconda.com/download?installer=miniconda), then in Terminal or PowerShell:

Continue to set up the environment which has some additional requirements from the general inference code
```bash
conda create -n cas python=3.11.8
conda activate cas
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124   # NVIDIA GPU
pip install torch==2.5.0                                                     # macOS
pip install -r requirements.txt
```

Run only the `torch` line for your system.

### nnU-Net folders

nnU-Net finds everything through three environment variables. Choose a parent folder with plenty of space
(preprocessing writes about 90 MB per training image for the 2D and 3D data, roughly 140 GB for the three
published folds) and edit the three lines in `util/env.sh`:

| Variable | Holds | Example |
|---|---|---|
| `nnUNet_raw` | The `DatasetXXX_ShoulderFoldN` folders. **This is the `-o` (`OUTPUT_DIR`) of `prepare_dataset.py`** | `/data/CAS/nnUNet_raw` |
| `nnUNet_preprocessed` | Plans and preprocessed data written by `preprocess.sh` | `/data/CAS/nnUNet_preprocessed` |
| `nnUNet_results` | Trained models written by the training scripts | `/data/CAS/nnUNet_results` |

```bash
export nnUNet_raw="${nnUNet_raw:-/data/CAS/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-/data/CAS/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-/data/CAS/nnUNet_results}"
```

Then load them in every new terminal, from the repository folder:

```bash
source util/env.sh
echo "$nnUNet_raw"
```

- `nnUNet_raw` is the folder that *directly contains* `Dataset000_ShoulderFold1`, `Dataset001_ShoulderFold2`, … , not
  one of those folders. If the datasets were built elsewhere, either move the `Dataset…` folders into `nnUNet_raw` or set
  `nnUNet_raw` to the folder that holds them.
- Keep the three folders separate (side by side, not inside each other) and use paths without spaces.
- The dataset ID passed to the scripts (`0`, `1`, `2`) is the number in the folder name (`Dataset000_…` → `0`).
- `util/env.sh` uses a variable that is already exported, so `export nnUNet_raw=...` before running a script overrides
  the file.

## Run

```bash
source util/env.sh

# 1. Build one dataset per fold (Dataset000, 001, 002 by default). OUTPUT_DIR must be $nnUNet_raw
python dataset_preparation/prepare_dataset.py -i <SOURCEDATA_IMAGE_DIR> -s <DERIVATIVES_SEGMENTATION_DIR> -m <METADATA_FILE> -o "$nnUNet_raw"

# 2. Plan and preprocess (use your dataset IDs). Runs on the CPU; no GPU needed
bash preprocessing/preprocess.sh 0 1 2

# 3. Train each fold
bash training/train_3d_resenc.sh 0     # primary model
bash training/train_2d_resenc.sh 0
bash training/train_3d_fullres.sh 0

# 4. Predict the held-out test set
bash inference/predict.sh "$nnUNet_raw/Dataset000_ShoulderFold1/imagesTs" predictions/fold1/3d_resenc \
    "$nnUNet_results/Dataset000_ShoulderFold1/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"
```

Model folders for the other two end in `nnUNetTrainer__nnUNetResEncUNetLPlans__2d` and
`nnUNetTrainer__nnUNetPlans__3d_fullres`.

## Segmenting new images

1. Convert DICOM to NIfTI (see the [guide](dataset_preparation/README.md#1-convert-dicom-to-nifti)).
2. Add `_0000` to each image filename (e.g. `subject01_0000.nii.gz`) and put them in one folder.
3. Remove hidden files from that folder (shown with `Cmd + Shift + .` on macOS, `Ctrl + H` on Linux), or run:
   `find path/to/images -maxdepth 1 -name '.*' -type f -delete`
4. Run `bash inference/predict.sh path/to/images path/to/output path/to/model`.

## Notes

- Models are trained with nnU-Net fold `all`: every training case is used. The "validation" scores nnU-Net
  prints are computed on those same cases, so they do not measure performance. Evaluate on `imagesTs`/`labelsTs`.
- All images, CT included, use z-score normalisation.
- `preprocess.sh` may print `Warning: Direction mismatch between segmentation and corresponding images` with
  directions that differ only after the 7th decimal place. This is floating-point rounding and can be ignored; a real
  orientation mismatch is fixed with `util/align_affines.py`.
- Preprocessing is CPU-only and gives the same result on macOS, Linux and Windows, so it can be run on a different
  machine from training. Copy `nnUNet_preprocessed` across and point the training machine's `nnUNet_preprocessed` at it.
- nnU-Net training is not seeded, so retrained weights will differ slightly (Bradshaw et al., 2023, *Radiol Artif Intell*).
