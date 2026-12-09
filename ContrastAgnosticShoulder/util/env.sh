#!/usr/bin/env bash
# nnU-Net paths. Edit the three paths below, or export the variables before running any script.
# nnUNet_raw must be the folder given to prepare_dataset.py with -o: the one that directly contains
# Dataset000_ShoulderFold1, Dataset001_ShoulderFold2, ... Keep the three folders separate and free of spaces.
export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet/nnUNet_results}"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
