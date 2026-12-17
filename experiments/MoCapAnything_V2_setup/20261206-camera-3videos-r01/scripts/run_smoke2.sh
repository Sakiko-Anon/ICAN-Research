#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
ZOO=$EXP/preprocessing/work/zoo
LOGDIR=$EXP/logs/smoke
OUT=$EXP/outputs/mav2_raw_smoke
mkdir -p "$LOGDIR" "$OUT" "$EXP/preprocessing/work/videos_smoke"
FFMPEG=$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
"$FFMPEG" -y -noautorotate -i "$EXP/inputs/normalized/01_VID_20261203_183137.mp4" -frames:v 32 -c:v libx264 -crf 18 -pix_fmt yuv420p -an \
  "$EXP/preprocessing/work/videos_smoke/Mannequin22#smoke32.mp4"
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export PYTHONPATH=$REPO
export MOCAP_SKIP_CLEAN=1
export BLENDER_BIN=""
CFG=$EXP/config/inference_smoke.yaml
cd "$REPO"
ln -sfn "$ZOO" "$REPO/zoo"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$LOGDIR/vram_before.txt"
{
  echo "SMOKE_START $(date)"
  python "$EXP/patches/inference/video2pose2rot.py" --config "$CFG"
  echo "SMOKE_END $(date) EXIT=$?"
} 2>&1 | tee "$LOGDIR/smoke.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$LOGDIR/vram_after.txt"
find "$OUT" -type f | head -80
