#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="tta-medclipsamv2"

#create conda env for dependencies
conda env create -n "$ENV_NAME" -f TTA-environment.yml

#download dataset for braintumor and breast tumor
DATA_ZIP="segmentation_datasets.zip"
DRIVE_ID="1uYtyg3rClE-XXPNuEz7s6gYq2p48Z08p"

if [ ! -d data/brain_tumors ] || [ ! -d data/breast_tumors ]; then
    # gdown lives inside conda env, use conda run
    conda run -n "$ENV_NAME" gdown "$DRIVE_ID" -O "$DATA_ZIP"
    unzip -q -o "$DATA_ZIP" 'data/brain_tumors/*' 'data/breast_tumors/*'
    rm "$DATA_ZIP"
else
    echo "data/brain_tumors and data/breast_tumors already exist, skipping download"
fi

# download model weights
# SAM weights
SAM_WEIGHTS="segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth"
if [ ! -f "$SAM_WEIGHTS" ]; then
    mkdir -p "$(dirname "$SAM_WEIGHTS")"
    wget -q --show-progress -O "$SAM_WEIGHTS" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
else
    echo "$SAM_WEIGHTS already exists, skipping download"
fi

# BiomedCLIP weights
BIOMEDCLIP_WEIGHTS="saliency_maps/model/pytorch_model.bin"
if [ ! -f "$BIOMEDCLIP_WEIGHTS" ]; then
    conda run -n "$ENV_NAME" gdown 1jjnZabUlc9_gpcP0d2nz_GNS-EGX0lq5 -O "$BIOMEDCLIP_WEIGHTS"
else
    echo "$BIOMEDCLIP_WEIGHTS already exists, skipping download"
fi
