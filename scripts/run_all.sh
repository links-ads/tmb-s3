#!/bin/bash
# Reproduce Table I: all 24 configurations x 3 seeds (72 runs), sequentially.
# On a SLURM cluster, submit scripts/train_and_test.sh as an array job instead.
set -euo pipefail

for CONFIG_PATH in configs/*.yaml; do
  for SEED in 17 42 127; do
    bash scripts/train_and_test.sh "$CONFIG_PATH" "$SEED"
  done
done

uv run tools/collect_results.py --csv table1.csv
