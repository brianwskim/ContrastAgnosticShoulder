#!/usr/bin/env bash
# Plan and preprocess one or more datasets.
# Usage: bash preprocessing/preprocess.sh DATASET_ID [DATASET_ID ...]   (e.g. 1 2 3)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../util/env.sh"
[ $# -ge 1 ] || { echo "Usage: $0 DATASET_ID [DATASET_ID ...]" >&2; exit 1; }

for id in "$@"; do
    # Residual encoder U-Net (L): plans and preprocessed data for 2d and 3d_fullres
    nnUNetv2_plan_and_preprocess -d "$id" -pl nnUNetPlannerResEncL -c 2d 3d_fullres --verify_dataset_integrity

    # Standard U-Net: plans only. Both planners share the same preprocessed 3d_fullres data
    # (data_identifier nnUNetPlans_3d_fullres).
    nnUNetv2_plan_experiment -d "$id" -pl ExperimentPlanner
done
