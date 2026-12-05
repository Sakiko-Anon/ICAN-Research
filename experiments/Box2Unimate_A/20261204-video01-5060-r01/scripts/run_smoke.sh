#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$PWD/intermediate/smoke/cache"
export TMPDIR="$PWD/intermediate/smoke/tmp"
export CUDA_CACHE_DISABLE=1
mkdir -p "$TMPDIR"
{
    echo "RUN_START $(date -Iseconds) external_inference.py"
    /home/felix/miniconda3/envs/unimate/bin/python -u scripts/external_inference.py
    result=$?
    echo "RUN_END $(date -Iseconds) external_inference.py exit=$result"
} > logs/smoke_runner.log 2>&1
exit "$result"
