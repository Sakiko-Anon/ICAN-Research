#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2

EXP=/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01
SRC=/mnt/d/Projects/SSH/ican/Input_Videos/Simple_Test
PREV=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
ZOO=$PREV/preprocessing/work/zoo

export PYTHONPATH=$REPO
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export MOCAP_SKIP_CLEAN=1
export BLENDER_BIN=""
unset PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$REPO"
ln -sfn "$ZOO" "$REPO/zoo"

mkdir -p "$EXP/logs/mav2" "$EXP/intermediate/mav2/videos_all"

NAMES=(
  "standing-idle"
  "standing-lifting_arm"
  "standing-bending_elbow"
  "standing-arm-elbow"
  "standing-leg-knee"
  "tpose-arms"
)

for name in "${NAMES[@]}"; do
  echo "=== MAV2: $name ==="
  vdir="$EXP/intermediate/mav2/videos_${name}"
  odir="$EXP/mocap/${name}/mav2_raw"
  mkdir -p "$vdir" "$odir"
  cp -f "$SRC/${name}.mp4" "$vdir/XBot#${name}.mp4"
  t0=$(date +%s.%N)
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$EXP/logs/mav2/${name}_vram_before.txt"
  python "$PREV/patches/inference/video2pose2rot.py" \
    --config "$EXP/config/mav2/inference_${name}.yaml" \
    2>&1 | tee "$EXP/logs/mav2/${name}.log"
  t1=$(date +%s.%N)
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$EXP/logs/mav2/${name}_vram_after.txt"
  python -c "import json; json.dump({'video':'$name','elapsed_s':round($t1-$t0,3)}, open('$EXP/logs/mav2/${name}_timing.json','w'), indent=2)"
done
echo "=== ALL 6 MAV2 COMPLETE ==="
