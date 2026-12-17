#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
ZOO=$EXP/preprocessing/work/zoo
export PYTHONPATH=$REPO HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export MOCAP_SKIP_CLEAN=1
export BLENDER_BIN=""
cd "$REPO"
ln -sfn "$ZOO" "$REPO/zoo"
echo "==== video01 expected_frames=371 $(date) ===="
mkdir -p "$EXP/preprocessing/work/videos_video01" "$EXP/logs/video01" "$EXP/outputs/mav2_raw_video01"
cp -f "$EXP/preprocessing/work/videos/Mannequin22#video01.mp4" "$EXP/preprocessing/work/videos_video01/"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/video01/vram_before.txt"
python "$EXP/patches/inference/video2pose2rot.py" --config "$EXP/config/inference_video01.yaml" 2>&1 | tee "$EXP/logs/video01/infer.log"
echo EXIT_video01=$? | tee -a "$EXP/logs/video01/infer.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/video01/vram_after.txt"
# TODO verify frames == 371 before next video
echo "==== video02 expected_frames=411 $(date) ===="
mkdir -p "$EXP/preprocessing/work/videos_video02" "$EXP/logs/video02" "$EXP/outputs/mav2_raw_video02"
cp -f "$EXP/preprocessing/work/videos/Mannequin22#video02.mp4" "$EXP/preprocessing/work/videos_video02/"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/video02/vram_before.txt"
python "$EXP/patches/inference/video2pose2rot.py" --config "$EXP/config/inference_video02.yaml" 2>&1 | tee "$EXP/logs/video02/infer.log"
echo EXIT_video02=$? | tee -a "$EXP/logs/video02/infer.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/video02/vram_after.txt"
# TODO verify frames == 411 before next video
echo "==== video03 expected_frames=362 $(date) ===="
mkdir -p "$EXP/preprocessing/work/videos_video03" "$EXP/logs/video03" "$EXP/outputs/mav2_raw_video03"
cp -f "$EXP/preprocessing/work/videos/Mannequin22#video03.mp4" "$EXP/preprocessing/work/videos_video03/"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/video03/vram_before.txt"
python "$EXP/patches/inference/video2pose2rot.py" --config "$EXP/config/inference_video03.yaml" 2>&1 | tee "$EXP/logs/video03/infer.log"
echo EXIT_video03=$? | tee -a "$EXP/logs/video03/infer.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/video03/vram_after.txt"
# TODO verify frames == 362 before next video
