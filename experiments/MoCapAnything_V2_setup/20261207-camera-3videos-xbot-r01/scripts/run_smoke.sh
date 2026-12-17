#!/usr/bin/env bash
set -u
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
ZOO=$EXP/preprocessing/work/zoo
VID=smoke
mkdir -p "$EXP/preprocessing/work/videos_$VID" "$EXP/logs/$VID" "$EXP/outputs/mav2_raw_$VID"
cp -f "$EXP/preprocessing/work/videos/XBot#smoke32.mp4" "$EXP/preprocessing/work/videos_$VID/"
export PYTHONPATH=$REPO
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export MOCAP_SKIP_CLEAN=1
export BLENDER_BIN=""
unset PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$REPO"
ln -sfn "$ZOO" "$REPO/zoo"
ln -sfn "$EXP/preprocessing/work/videos" "$REPO/videos"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tee "$EXP/logs/$VID/vram_before.txt"
echo "SMOKE_START $(date)" | tee "$EXP/logs/$VID/smoke.log"
set +e
python "$EXP/patches/inference/video2pose2rot.py" --config "$EXP/config/inference_smoke.yaml" 2>&1 | tee -a "$EXP/logs/$VID/smoke.log"
EC=${PIPESTATUS[0]}
set -e
echo "SMOKE_END $(date) EXIT=$EC" | tee -a "$EXP/logs/$VID/smoke.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tee "$EXP/logs/$VID/vram_after.txt"
exit $EC
