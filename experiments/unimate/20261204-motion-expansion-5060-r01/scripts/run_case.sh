#!/bin/bash
set -euo pipefail
CASE=${1:?case A/B/C/D}
SEED=${2:?seed}
OVERLAP=${3:?overlap}
source "$(dirname "$0")/env.sh"
TAG="${CASE}_o${OVERLAP}_s${SEED}"
OUT="$RUN/outputs/$TAG"
LOG="$RUN/logs/${TAG}_sample.log"
CMD=("$PYTHON" -m unimate.inference.sample
  --exp_dir "$EXP_DIR"
  --model_path "$CKPT"
  --output_dir "$OUT"
  --num_repetitions 1
  --batch_size 1
  --cfg_scale 3.0
  --seed "$SEED"
  --motion_expand
  --expand_overlap "$OVERLAP"
  --test_cases_json "$RUN/cases/$CASE.json"
  --only_save_motion)
printf '%q ' "${CMD[@]}" > "$RUN/logs/${TAG}_command.txt"
printf '\n' >> "$RUN/logs/${TAG}_command.txt"
(
  echo "TAG=$TAG CASE=$CASE SEED=$SEED OVERLAP=$OVERLAP"
  echo "START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader
  /usr/bin/time -v "${CMD[@]}"
  status=$?
  echo "END_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "EXIT=$status"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader
  exit "$status"
) > "$LOG" 2>&1
"$PYTHON" "$RUN/scripts/register_job.py" "$CASE" "$SEED" "$OVERLAP" >> "$LOG" 2>&1
