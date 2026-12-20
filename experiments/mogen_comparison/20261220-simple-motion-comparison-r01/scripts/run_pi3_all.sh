#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate s1bbox

EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01
SRC=/mnt/d/Projects/SSH/ican/Input_Videos/Simple_Test
mkdir -p "$EXP/logs/mocap"

# Preserve original 504x504 smoke test log if present
if [[ -f "$EXP/logs/mocap/standing-idle_pi3.json" ]]; then
  cp -n "$EXP/logs/mocap/standing-idle_pi3.json" "$EXP/logs/mocap/standing-idle_pi3_504_smoke.json" || true
fi

declare -a SPECS=(
  "standing-idle:4"
  "standing-lifting_arm:5"
  "standing-bending_elbow:6"
  "standing-arm-elbow:8"
  "standing-leg-knee:6"
  "tpose-arms:8"
)

for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"
  interval="${spec##*:}"
  echo "=== Pi3: $name (interval=$interval) ==="
  python "$EXP/scripts/run_pi3.py" \
    --data_path "$SRC/${name}.mp4" \
    --save_path "$EXP/mocap/${name}/pi3_work" \
    --interval "$interval" \
    --meta_out "$EXP/logs/mocap/${name}_pi3.json" \
    2>&1 | tee "$EXP/logs/mocap/${name}_pi3.log"
done
echo "=== ALL 6 PI3 COMPLETE ==="
