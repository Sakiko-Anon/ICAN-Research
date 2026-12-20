#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate s2motion
EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01
mkdir -p "$EXP/logs/m1"

NAMES=(
  "standing-idle"
  "standing-lifting_arm"
  "standing-bending_elbow"
  "standing-arm-elbow"
  "standing-leg-knee"
  "tpose-arms"
)

for name in "${NAMES[@]}"; do
  for seed in 42 43; do
    echo "=== DancingBox M1: $name seed=$seed ==="
    python "$EXP/scripts/run_dancingbox_mogen.py" \
      --exp_dir "$EXP" \
      --video "$name" \
      --seed "$seed" \
      --num_samples 1 \
      2>&1 | tee "$EXP/logs/m1/${name}_s${seed}.log"
  done
done
echo "=== ALL 12 M1 RUNS COMPLETE ==="
