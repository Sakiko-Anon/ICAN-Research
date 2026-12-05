#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_CACHE_DISABLE=1
export XDG_CACHE_HOME="$PWD/intermediate/m4/cache"
export TMPDIR="$PWD/intermediate/m4/tmp"
mkdir -p "$TMPDIR" || exit 1
set -o noclobber
{
    echo "RUN_START $(date -Iseconds) m4_inference.py"
    /home/felix/miniconda3/envs/unimate/bin/python -u scripts/m4_inference.py
    result=$?
    echo "RUN_END $(date -Iseconds) m4_inference.py exit=$result"
    exit "$result"
} > logs/m4_runner.log 2>&1
