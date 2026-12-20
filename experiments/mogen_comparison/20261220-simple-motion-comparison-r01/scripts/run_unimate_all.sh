#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate unimate
EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01
mkdir -p "$EXP/logs/unimate"

NAMES=(
  "standing-idle"
  "standing-lifting_arm"
  "standing-bending_elbow"
  "standing-arm-elbow"
  "standing-leg-knee"
  "tpose-arms"
)

for name in "${NAMES[@]}"; do
  for scope in win60 full; do
    for mode in dense sparse; do
      for seed in 42 43; do
        echo "=== UniMate: $name $mode $scope s$seed ==="
        python "$EXP/scripts/run_unimate_52.py" \
          --exp_dir "$EXP" \
          --video "$name" \
          --mode "$mode" \
          --scope "$scope" \
          --seed "$seed" \
          2>&1 | tee "$EXP/logs/unimate/${name}_${mode}_${scope}_s${seed}.log"
      done
    done
  done
done
echo "=== ALL 48 UNIMATE RUNS COMPLETE ==="
