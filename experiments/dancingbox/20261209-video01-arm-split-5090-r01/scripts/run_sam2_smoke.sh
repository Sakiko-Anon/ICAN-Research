#!/bin/bash
set -euo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/dancingbox/20261209-video01-arm-split-5090-r01
DB=/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox
SAM2=$DB/sam2
GROUP=${1:?group A or B}
WD=$EXP/intermediate/work_$GROUP
LOG=$EXP/logs/sam2_smoke_${GROUP}.log
VRAM=$EXP/logs/sam2_smoke_${GROUP}_vram.txt
TIMINGS=$EXP/logs/sam2_smoke_${GROUP}_timing.txt

source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate s1bbox
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$DB:$SAM2:${PYTHONPATH:-}
cd "$DB"

# ensure clicks synced
cp -f "$EXP/inputs/clicks_${GROUP}.json" "$WD/clicks.json"

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$VRAM" &
MON=$!
START=$(date +%s)
set +e
python sam2/testSAM2.py --work-dir "$WD" --save_video True > "$LOG" 2>&1
RC=$?
set -e
END=$(date +%s)
kill "$MON" 2>/dev/null || true
wait "$MON" 2>/dev/null || true
PEAK=$(awk 'BEGIN{m=0} /^[0-9]+$/{if($1>m)m=$1} END{print m}' "$VRAM")
{
  echo "group=$GROUP"
  echo "exit_code=$RC"
  echo "elapsed_sec=$((END-START))"
  echo "peak_gpu_mib=$PEAK"
  echo "n_images=$(ls "$WD/images_processed"/*.jpg | wc -l)"
  echo "n_seg_png=$(ls "$WD/images_segmented"/*.png 2>/dev/null | wc -l)"
  echo "n_seg_npy=$(ls "$WD/point_maps_segmented"/*.npy 2>/dev/null | wc -l)"
  echo "video_segments=$(test -f "$WD/video_segments.npy" && echo YES || echo NO)"
} | tee "$TIMINGS"
exit "$RC"
