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

# Prepare align_ref front=[0, 0, 1] since XBot already faces +Z
mkdir -p "$WORK/align_ref/XBot"
$PYTHON -c "import numpy as np; np.save('$WORK/align_ref/XBot/front.npy', np.array([0., 0., 1.]))"

# Clean previous partial outputs so stages re-run cleanly with XBot-Motion.fbx and front=[0,0,1]
rm -rf "$ZOO/fixed_fbx" "$ZOO/characters_fix_facezplus" "$ZOO/characters_face_zplus" "$ZOO/motions" "$ZOO/motions_face_zplus" "$ZOO/bvh" "$ZOO/bvh_pose"

cd "$REPO"
ln -sfn "$ZOO" "$REPO/zoo"

STAGES="move_fbx,fix_fbx,extract_char,align_faces,rotate_bvh,extract_pose,species_info,scale_cache" \
DATA_ROOT="$WORK/Truebone_Z-OO" \
ZOO_ROOT="$ZOO" \
BLENDER="$BLENDER" \
PYTHON="$PYTHON" \
ALIGN_REF_DIR="$WORK/align_ref" \
    bash preprocess/run_pipeline.sh

echo "=== VERIFY ZOO ARTIFACTS ==="
ls -la "$ZOO/species_info_dict.npy" "$ZOO/cache/__mesh2pose1002_species_scale_cache.pkl"
ls -la "$ZOO/bvh/XBot#XBot-Motion/" | head -n 10
ls -la "$ZOO/bvh_pose/XBot#XBot-Motion/" | head -n 10
