#!/bin/bash
set -euo pipefail
export RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01
export REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
export EXP_DIR="$REPO/outputs/unimate_uniml3d_f60_v3"
export CKPT="$EXP_DIR/checkpoints/checkpoint_step_150000.pt"
export PYTHON="$HOME/miniconda3/envs/unimate/bin/python"
export PYTHONPATH="$REPO:$HOME/miniconda3/envs/unimate/lib/python3.10/site-packages"
export PATH="$HOME/miniconda3/envs/unimate/bin:$HOME/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$HOME/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0
export MPLCONFIGDIR="$RUN/logs/mpl"
export TMPDIR="$RUN/logs/tmp"
export XDG_CACHE_HOME="$RUN/logs/cache"
export BLENDER_USER_CONFIG="$RUN/logs/blender_config"
export BLENDER_USER_SCRIPTS="$RUN/logs/blender_scripts"
mkdir -p "$RUN/logs" "$RUN/logs/mpl" "$RUN/logs/tmp" "$RUN/logs/cache" "$RUN/logs/blender_config" "$RUN/logs/blender_scripts" "$RUN/jobs"
cd "$REPO"
