#!/bin/bash
# Train one configuration with one seed, then evaluate its best checkpoint on the
# test split with the protocol used in the paper.
#
#   bash scripts/train_and_test.sh configs/21_temporal_convlstm_segformer_both_subset.yaml 17
#
# Paper results: every config in configs/ with seeds 17, 42 and 127
# (see scripts/run_all.sh), aggregated with tools/collect_results.py.
set -euo pipefail

CONFIG_PATH=$1
SEED=$2
BASE_NAME=$(grep -m1 "base_name:" "$CONFIG_PATH" | awk '{print $2}')

echo "Training ${CONFIG_PATH} seed=${SEED}"
uv run tools/launch.py train "$CONFIG_PATH" --seed "$SEED"

# Newest run directory of this config/seed and its best checkpoint (highest val fire_dice).
EXP_DIR=$(ls -dt outputs/*_"${BASE_NAME}"_seed"${SEED}" | head -1)
CHECKPOINT=$(ls "$EXP_DIR"/checkpoints/epoch*-fire_dice*.ckpt \
  | awk -F'fire_dice' '{print $2 "\t" $0}' | sort -n | tail -n 1 | cut -f2)
echo "Testing ${CHECKPOINT}"

# Test protocol: full-image sliding-window inference, prediction of the last frame,
# WorldCover snow/ice (7) and permanent water (8) forced to unburned.
uv run tools/launch.py test "$EXP_DIR" -c "$CHECKPOINT" \
  --temporal-agg last_full \
  --burnt-vote-threshold 0.5 \
  --water-mask-key landcover \
  --water-mask-value 7 8
