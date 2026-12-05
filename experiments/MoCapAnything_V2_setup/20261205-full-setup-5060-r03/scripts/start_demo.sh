#!/usr/bin/env bash
set -euo pipefail

run_dir=${MOCAP_RUN_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
workspace=$(cd -- "$run_dir/../../.." && pwd)
repo="$workspace/MoCapAnything_V2"
env_dir=${MOCAP_ENV_DIR:-$HOME/miniconda3/envs/mocapanything_v2}
export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo"
export HF_HOME=${HF_HOME:-$env_dir/.mocap-hf}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export APP_HOST=127.0.0.1 APP_PORT=${APP_PORT:-7860}
export GRADIO_ANALYTICS_ENABLED=False
export GRADIO_TEMP_DIR="$run_dir/intermediate/gradio"
export BLENDER_BIN=${BLENDER_BIN:-"$run_dir/scripts/blender_windows.sh"}
export MOCAP_RENDER_TMP="$run_dir/intermediate/render-bridge"
export MPLCONFIGDIR="$run_dir/intermediate/matplotlib"
export XDG_CACHE_HOME="$run_dir/intermediate/cache"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export SAM2_MODEL=${SAM2_MODEL:-"$repo/.setup_work/models/sam2.1-hiera-base-plus"}
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
mkdir -p "$GRADIO_TEMP_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

cd "$repo"
exec "$env_dir/bin/python" demo/app.py
