#!/usr/bin/env bash
# nnU-Net paths. Edit here, or export the variables before running any script.
export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet/nnUNet_results}"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
