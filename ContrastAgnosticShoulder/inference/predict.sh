#!/usr/bin/env bash
# Segment a folder of images with a trained model.
# Usage: bash inference/predict.sh IMAGE_DIR OUTPUT_DIR MODEL_DIR [extra nnU-Net options]
#   IMAGE_DIR  images named *_0000.nii.gz
#   MODEL_DIR  folder containing plans.json, dataset.json and fold_all/
set -euo pipefail
[ $# -ge 3 ] || { echo "Usage: $0 IMAGE_DIR OUTPUT_DIR MODEL_DIR [options]" >&2; exit 1; }
images="$1"; output="$2"; model="$3"; shift 3

compgen -G "$images/*_0000.nii.gz" > /dev/null || { echo "ERROR: no *_0000.nii.gz files in $images" >&2; exit 1; }
hidden=$(find "$images" -maxdepth 1 -name '.*' -type f)
[ -z "$hidden" ] || { echo "ERROR: remove hidden files from $images first:" >&2; echo "$hidden" >&2; exit 1; }
[ -d "$model/fold_all" ] || { echo "ERROR: $model/fold_all not found" >&2; exit 1; }

nnUNetv2_predict_from_modelfolder -i "$images" -o "$output" -m "$model" -f all -chk checkpoint_final.pth "$@"
