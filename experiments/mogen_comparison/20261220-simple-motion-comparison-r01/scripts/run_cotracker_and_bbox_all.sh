#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate s1bbox
EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01

declare -a SPECS=(
  "standing-idle:standing"
  "standing-lifting_arm:standing"
  "standing-bending_elbow:standing"
  "standing-arm-elbow:standing"
  "standing-leg-knee:standing"
  "tpose-arms:tpose"
)

for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"
  pose="${spec##*:}"
  echo "=== CoTracker3 + PCA OBB: $name ($pose) ==="
  python "$EXP/scripts/run_cotracker.py" \
    --images_dir "$EXP/mocap/${name}/pi3_work/images_processed" \
    --masks_npz "$EXP/mocap/${name}/masks/raw_masks.npz" \
    --out_npz "$EXP/mocap/${name}/tracks/cotracker.npz" \
    --meta_out "$EXP/logs/mocap/${name}_cotracker.json" \
    2>&1 | tee "$EXP/logs/mocap/${name}_cotracker.log"
  python "$EXP/scripts/fit_split_bboxes.py" \
    --pi3_dir "$EXP/mocap/${name}/pi3_work" \
    --masks_npz "$EXP/mocap/${name}/masks/raw_masks.npz" \
    --out_dir "$EXP/mocap/${name}/bbox_split" \
    --init_pose "$pose" \
    2>&1 | tee "$EXP/logs/mocap/${name}_bbox.log"
done
echo "=== ALL 6 COTRACKER + BBOX COMPLETE ==="
