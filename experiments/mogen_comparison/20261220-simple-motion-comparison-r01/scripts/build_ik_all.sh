#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate unimate
EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01
mkdir -p "$EXP/logs/ik"

NAMES=(
  "standing-idle"
  "standing-lifting_arm"
  "standing-bending_elbow"
  "standing-arm-elbow"
  "standing-leg-knee"
  "tpose-arms"
)

for name in "${NAMES[@]}"; do
  echo "=== IK + Interp + UniMate Feats: $name ==="
  python "$EXP/scripts/build_ik_and_interp.py" \
    --exp_dir "$EXP" \
    --video "$name" \
    2>&1 | tee "$EXP/logs/ik/${name}.log"
done
echo "=== ALL 6 IK + INTERP COMPLETE ==="
