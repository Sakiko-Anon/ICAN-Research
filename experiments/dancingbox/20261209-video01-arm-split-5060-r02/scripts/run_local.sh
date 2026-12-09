#!/usr/bin/env bash
set -euo pipefail
export TZ=Asia/Shanghai
here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/../../.." && pwd)
db=$root/dancingbox/DancingBox/step1_bbox
py=/home/felix/miniconda3/envs/s1bbox/bin/python
export PYTHONPATH="$db:$db/sam2${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=${1:?version}
attempt=${2:?unique attempt directory name, e.g. full}
shift 2
out="$here/outputs/$tag/$attempt"
log="$here/logs/$tag/$attempt"
if [[ -e "$out" || -e "$log" ]]; then
    echo "Attempt exists: $out or $log" >&2
    exit 2
fi
mkdir -p "$(dirname "$log")"
mkdir "$log"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 1 > "$log/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
cd "$db"
{
    date -Iseconds
    printf '%q ' "$py" "$here/scripts/run_sam2.py" "$tag" "$out" "$@"
    printf '\n'
    set +e
    "$py" "$here/scripts/run_sam2.py" "$tag" "$out" "$@"
    rc=$?
    set -e
    echo "EXIT=$rc"
    date -Iseconds
    exit "$rc"
} 2>&1 | tee "$log/run.log"