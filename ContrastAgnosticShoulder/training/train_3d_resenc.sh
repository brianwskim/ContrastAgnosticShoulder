#!/usr/bin/env bash
# Train the 3D ResEncUNet (primary model) on all training cases (fold "all", no internal validation; 1000 epochs).
# Usage: bash training/train_3d_resenc.sh DATASET_ID [nnUNetv2_train options, e.g. --c to resume]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../util/env.sh"
[ $# -ge 1 ] || { echo "Usage: $0 DATASET_ID [nnUNetv2_train options]" >&2; exit 1; }
id="$1"; shift

nnUNetv2_train "$id" 3d_fullres all -tr nnUNetTrainer -p nnUNetResEncUNetLPlans "$@"
