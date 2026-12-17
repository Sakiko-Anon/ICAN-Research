#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
ZOO=$EXP/preprocessing/work/zoo
LOG=$EXP/logs/preprocessing/encode_ref.log
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export PYTHONPATH=$REPO
ln -sfn "$ZOO" "$REPO/zoo"
cd "$REPO"
{
  echo "ENCODE_START $(date)"
  ls -la "$ZOO/image/Mannequin22#Mannequin22-Walk/y0/"
  python preprocess/preprocess_image_only.py --dataset_root "$ZOO"
  echo "ENCODE_END $(date)"
  find "$ZOO/npz_train_image_only" -type f -ls
  python - <<'PY'
import numpy as np
from pathlib import Path
p=Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/preprocessing/work/zoo/npz_train_image_only")
for f in p.rglob("*.npz"):
    z=np.load(f)
    print(f, {k:z[k].shape for k in z.files})
PY
} 2>&1 | tee "$LOG"
