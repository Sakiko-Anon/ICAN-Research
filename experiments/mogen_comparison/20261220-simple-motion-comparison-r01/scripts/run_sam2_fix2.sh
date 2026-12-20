#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate s1bbox
EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01
for name in standing-leg-knee tpose-arms; do
  echo "=== SAM2 v2: $name ==="
  python "$EXP/scripts/run_sam2.py" \
    --images_dir "$EXP/mocap/${name}/pi3_work/images_processed" \
    --clicks_json "$EXP/mocap/${name}/clicks.json" \
    --out_npz "$EXP/mocap/${name}/masks/raw_masks.npz" \
    --overlay_dir "$EXP/mocap/${name}/overlays" \
    --meta_out "$EXP/logs/mocap/${name}_sam2_v2.json" \
    2>&1 | tee "$EXP/logs/mocap/${name}_sam2_v2.log"
done
