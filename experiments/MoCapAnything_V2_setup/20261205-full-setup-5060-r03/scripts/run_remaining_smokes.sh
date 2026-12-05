#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
tools_dir="$run_dir/../20261205-zoo-smoke-5060-r01/scripts"
env_dir=${MOCAP_ENV_DIR:-$HOME/miniconda3/envs/mocapanything_v2}
mkdir -p "$run_dir/logs"
for i in {1..120}; do
    [[ -s "$run_dir/outputs/zoo/exit-code" ]] && break
    sleep 2
done
[[ $(cat "$run_dir/outputs/zoo/exit-code") == 0 ]]
"$env_dir/bin/python" "$tools_dir/verify_run.py" \
    "$run_dir/outputs/zoo/results/demo_zoo/nbg_zoo" --expected 1 > "$run_dir/logs/zoo-verification.json"
bash "$run_dir/scripts/run_batch.sh" obj \
    '97e2fc5c-50e4-5199-8632-99fa7160b126#97e2fc5c-50e4-5199-8632-99fa7160b126_y30.mp4'
bash "$run_dir/scripts/run_batch.sh" wild 'Pirrana#Pirrana_Act1.mp4'
status=0
for variant in obj wild; do
    "$env_dir/bin/python" "$tools_dir/verify_run.py" \
        "$run_dir/outputs/$variant/results/demo_$variant/nbg_$variant" --expected 1 \
        > "$run_dir/logs/$variant-verification.json" || status=1
done
exit "$status"
