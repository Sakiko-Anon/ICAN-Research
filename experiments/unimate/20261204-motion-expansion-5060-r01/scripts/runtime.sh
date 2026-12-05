#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
{
  echo "DATE_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "WSL_OS"; sed -n '1,8p' /etc/os-release
  echo "PYTHON"; "$PYTHON" --version
  "$PYTHON" -c 'import sys,torch,numpy,PIL,imageio_ffmpeg; print(sys.executable); print("torch",torch.__version__,"cuda",torch.cuda.is_available()); print("numpy",numpy.__version__); print("ffmpeg",imageio_ffmpeg.get_ffmpeg_exe())'
  echo "BLENDER"; blender --version | sed -n '1,3p'
  echo "GPU"; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader
  echo "CHECKPOINT"; sha256sum "$CKPT"
  echo "GO2"; sha256sum assets/examples/unitree_go2/cond.npy assets/examples/unitree_go2/unitree_go2.glb
  echo "SHEEP"; sha256sum /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/inputs/SheepChain/cond.npy /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/inputs/SheepChain/Sheep.glb
} > "$RUN/logs/runtime.log" 2>&1
