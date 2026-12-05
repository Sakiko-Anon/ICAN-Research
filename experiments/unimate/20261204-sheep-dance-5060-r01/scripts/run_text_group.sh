#!/bin/bash
set -uo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
group=$1
prompts=$2
shift 2
mkdir -p "$run/logs" "$run/outputs"
status=0
for seed in "$@"; do
    echo "START group=$group seed=$seed $(date -Is)"
    if bash "$run/scripts/sample_text.sh" "$group" "$seed" "$prompts"; then
        echo "DONE group=$group seed=$seed $(date -Is)"
    else
        code=$?
        echo "FAILED group=$group seed=$seed exit=$code $(date -Is)"
        status=1
    fi
done
exit "$status"
