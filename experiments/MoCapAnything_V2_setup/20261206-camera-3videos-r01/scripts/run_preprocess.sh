#!/usr/bin/env bash
set -eo pipefail
export PATH="$HOME/.local/bin:$PATH"
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
WORK=$EXP/preprocessing/work
LOG=$EXP/logs/preprocessing/run_preprocess.log
mkdir -p "$EXP/logs/preprocessing"
export BLENDER=/home/felix/blender-4.0.2-linux-x64/blender
export PYTHON=/home/felix/miniconda3/envs/mocapanything_v2/bin/python
export DATA_ROOT=$WORK/Truebone_Z-OO
export ZOO_ROOT=$WORK/zoo
export VIDEO_ROOT=$WORK/videos
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export PYTHONPATH=$REPO
# Put ffmpeg on PATH for extract_frames
FFMPEG_DIR=$(dirname "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')")
export PATH="$FFMPEG_DIR:$PATH"
cd "$REPO"
# Only process Mannequin22 folder: DATA_ROOT should contain only that character
# Already the case.
{
  echo "START $(date)"
  echo "BLENDER=$BLENDER"
  "$BLENDER" --version | head -2
  bash examples/custom_rig/run.sh Mannequin22
  echo "END $(date) EXIT=$?"
} 2>&1 | tee "$LOG"
