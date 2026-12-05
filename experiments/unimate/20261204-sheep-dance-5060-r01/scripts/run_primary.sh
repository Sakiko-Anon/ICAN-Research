#!/bin/bash
set -uo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$run/logs" "$run/outputs"
status=0
for seed in 42 43; do
    echo "START primary seed=$seed $(date -Is)"
    if bash "$run/scripts/sample_primary.sh" "$seed"; then
        echo "DONE primary seed=$seed $(date -Is)"
    else
        code=$?
        echo "FAILED primary seed=$seed exit=$code $(date -Is)"
        status=1
    fi
done
exit "$status"
