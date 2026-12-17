#!/usr/bin/env bash
set -euo pipefail
export TZ=Asia/Shanghai
here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/../../.." && pwd)
db="$root/dancingbox/DancingBox/step1_bbox"
export PYTHONPATH="$db:$db/sam2"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag="$1"; attempt="$2"
log="$here/logs/runs/${tag}_${attempt}"
mkdir "$log"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 1 > "$log/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
cd "$db"
{ date -Iseconds; set +e; /home/felix/miniconda3/envs/s1bbox/bin/python "$here/scripts/infer.py" "$tag" "$attempt"; rc=$?; echo "EXIT=$rc"; date -Iseconds; exit "$rc"; } 2>&1 | tee "$log/run.log"
