#!/bin/bash

# custom config

set -u
set -e
# Enter the path to your dataset
DATASET=$1
TRANSFORMS=$2
SEED=$3
OUT=${4:?need an output dir}


python TTA/augment_saliency_maps_input.py \
${DATASET}/test_images \
${OUT}/TTA_images \
--json saliency_maps/text_prompts/breast_tumors_testing.json \
--overwrite \
--transforms $TRANSFORMS

python saliency_maps/generate_saliency_maps.py \
--input-path ${OUT}/TTA_images/images \
--output-path ${OUT}/saliency \
--model-name BiomedCLIP \
--finetuned \
--json-path ${OUT}/TTA_images/prompts.json \
--reproduce \
--vvar 1.0 \
--vbeta 1.0 \
--vlayer 9 \
--seed ${SEED}

python postprocessing/postprocess_saliency_maps.py \
--input-path ${DATASET}/test_images \
--output-path ${OUT}/coarse \
--sal-path ${OUT}/saliency \
--postprocess kmeans \
--filter

python TTA/average_images.py \
${OUT}/TTA_images/transforms.csv \
${OUT}/coarse \
${OUT}/coarse_avg \
--overwrite \
--majority_vote

# python segment-anything/prompt_sam.py \
python ~/mdsp/tools/prompt_sam_compat.py \
--input ${DATASET}/test_images \
--mask-input ${OUT}/coarse_avg \
--output ${OUT}/sam \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes

python evaluation/eval.py \
--gt_path ${DATASET}/test_masks \
--seg_path ${OUT}/sam