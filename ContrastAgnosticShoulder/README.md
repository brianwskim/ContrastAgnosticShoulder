# Contrast-agnostic shoulder segmentation

nnU-Net code for segmenting twelve shoulder ROIs (9 muscles and 3 bones) on MRI and CT.
As of December 2026, this replicates the process for a study under review... and will be updated accordingly

| Folder | Content |
|---|---|
| `dataset_preparation` | Subject-level fold split and conversion to nnU-Net format ([guide](dataset_preparation/README.md)) |
| `preprocessing` | Planning and preprocessing |
| `training` | 3D ResEncUNet (primary), 2D ResEncUNet, standard 3D U-Net |
| `inference` | Prediction from a trained model folder |
| `util` | nnU-Net paths (`env.sh`), segmentation alignment (`align_affines.py`) |

## Setup

Python 3.11.8 and a CUDA GPU (the ResEnc L plans target 24 GB).

```bash
pip install -r requirements.txt
```

Set the nnU-Net folders in `util/env.sh`, then load them in your shell:

```bash
source util/env.sh
```

## Run

```bash
# 1. Build datasets
python dataset_preparation/prepare_dataset.py -i images -s segmentations -m metadata.csv -o "$nnUNet_raw" -k 3

# 2. Plan and preprocess
bash preprocessing/preprocess.sh 1 2 3  # this should be updated to match wherever your DatasetXXX is for each fold (eg, if using Dataset001, 003 and, 004, then type "1 3 4")

# 3. Train
bash training/train_3d_resenc.sh 1     # primary model
bash training/train_2d_resenc.sh 1
bash training/train_3d_fullres.sh 1

# 4. Predict the holdout test set
bash inference/predict.sh "$nnUNet_raw/Dataset001_ShoulderFold1/imagesTs" predictions/fold1/3d_resenc \
    "$nnUNet_results/Dataset001_ShoulderFold1/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"
```

Model folders for the other two end in `nnUNetTrainer__nnUNetResEncUNetLPlans__2d` and
`nnUNetTrainer__nnUNetPlans__3d_fullres`.

## Notes

- Models are trained with nnU-Net fold `all`: every training case is used. The "validation" scores nnU-Net
  prints are computed on those same cases, so they do not measure performance. Evaluate on `imagesTs`/`labelsTs`.
- All images, CT included, use z-score normalisation.
- nnU-Net training is not seeded, so retrained weights will differ slightly, representing potential selection optimism (Bradshaw et al., 2023, *Radiol Artif Intell*)