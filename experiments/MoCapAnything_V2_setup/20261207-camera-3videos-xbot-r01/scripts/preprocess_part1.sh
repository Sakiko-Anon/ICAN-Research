#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2

EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
WORK=$EXP/preprocessing/work
ZOO=$WORK/zoo

export PYTHONPATH=$REPO
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export BLENDER=/home/felix/blender-4.0.2-linux-x64/blender
export PYTHON=/home/felix/miniconda3/envs/mocapanything_v2/bin/python

FFMPEG=$($PYTHON -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
if [ ! -f "$WORK/videos/XBot#smoke32.mp4" ]; then
    "$FFMPEG" -y -i "$WORK/videos/XBot#video01.mp4" -frames:v 32 -c:v libx264 -crf 18 -an "$WORK/videos/XBot#smoke32.mp4"
fi

cd "$REPO"
STAGES="move_fbx,fix_fbx,extract_char,align_faces" \
DATA_ROOT="$WORK/Truebone_Z-OO" \
ZOO_ROOT="$ZOO" \
BLENDER="$BLENDER" \
PYTHON="$PYTHON" \
    bash preprocess/run_pipeline.sh

echo "=== CHECK FRONT.NPY ==="
ls -la "$ZOO/characters_face_zplus/XBot/" || true
if [ -f "$ZOO/characters_face_zplus/XBot/front.npy" ]; then
    $PYTHON -c "import numpy as np; print('front.npy:', np.load('$ZOO/characters_face_zplus/XBot/front.npy'))"
fi
echo "=== CHECK MOTIONS ==="
ls -la "$ZOO/motions_face_zplus/" || true
