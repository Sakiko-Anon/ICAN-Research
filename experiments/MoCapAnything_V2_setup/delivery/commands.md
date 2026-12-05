# 本机命令

任务 `20261205-mocapanything-v2-setup`。时间均为北京时间。

## 仓库与环境

```bash
cd /mnt/d/Projects/SSH/ican/MoCapAnything_V2
nvidia-smi
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
git remote -v
git rev-parse HEAD
git status --short
mkdir -p .setup_work/{conda-pkgs,tmp,xdg,config,matplotlib} logs
export TZ=Asia/Shanghai
export CONDA_PKGS_DIRS="$PWD/.setup_work/conda-pkgs"
export TMPDIR="$PWD/.setup_work/tmp"
export XDG_CACHE_HOME="$PWD/.setup_work/xdg"
export XDG_CONFIG_HOME="$PWD/.setup_work/config"
export CONDA_NO_PLUGINS=true CONDA_SOLVER=classic CONDA_NOTICES=false CONDA_REGISTER_ENVS=false
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda create -n mocapanything_v2 python=3.10 pip -y -q
conda activate mocapanything_v2
export TMPDIR="$CONDA_PREFIX/.mocap-tmp"
mkdir -p "$TMPDIR"

export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONNOUSERSITE=1
python -m pip install 'torch==2.9.0+cu128' 'torchvision==0.24.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'numpy==1.26.4' 'opencv-python==4.11.0.86' 'pillow==12.3.0' \
  'matplotlib==3.7.3' 'scipy==1.11.4' 'scikit-image==0.22.0' 'trimesh==4.9.0' \
  'roma==1.5.4' 'pyyaml==6.0.3' 'tqdm==4.67.1' 'huggingface_hub==0.36.0' \
  'transformers==4.57.1' imageio-ffmpeg tensorboard
python -m pip check
```

## 下载与冒烟

本次在样例下载遭遇 HF 限流后停止，GPU 冒烟命令留待快照补齐后运行。

有其他 GPU 计算进程时停止。Hugging Face 要求登录或拒绝访问时停止。

```bash
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/.setup_work/matplotlib"
export CUDA_CACHE_PATH="$PWD/.setup_work/xdg/nvidia-compute"
export TRITON_CACHE_DIR="$PWD/.setup_work/xdg/triton"
export __GL_SHADER_DISK_CACHE_PATH="$PWD/.setup_work/xdg/nvidia-gl"
export BLENDER_BIN=/home/felix/blender-4.0.2-linux-x64/blender
export HF_HOME=/home/felix/hf-cache
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE SHARD_ID SHARD_COUNT

python .setup_work/validate-cuda.py
hf download kehong/MoCapAnythingV2-weights --local-dir ./checkpoints
sha256sum checkpoints/video2pos2rot_epoch60.pt
hf download kehong/MoCapAnythingV2-data-sample --repo-type dataset --local-dir ./demo/data
nvidia-smi
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
python inference/video2pose2rot.py --config demo/configs/demo_zoo.yaml
```

样例下载遇到 TLS EOF 后，用同一 HF CLI 恢复。`.setup_work/hf-retry.py` 仅为 GET/HEAD 增加连接重试，保留认证错误的原始响应。

```bash
python .setup_work/hf-retry.py download kehong/MoCapAnythingV2-data-sample \
  --repo-type dataset --local-dir ./demo/data --max-workers 6
```

实际运行用 `.setup_work/smoke.py` 启动同一推理命令，同时每 200 ms 记录整卡显存。日志收到 CUDA OOM 或认证错误时停止本次推理进程。

```bash
set -o pipefail
python .setup_work/smoke.py 2>&1 | tee logs/smoke-zoo.log
sha256sum -c setup_docs/SHA256SUMS.txt
```

## 禁区旁证

在推理工作前后对同一批路径生成元数据清单哈希。清单含路径、文件类型、大小、修改时间和符号链接目标。

```bash
for d in dancingbox unimate experiments/Box2Unimate_A; do
  find "../$d" -printf '%p\t%y\t%s\t%T@\t%l\n' |
    LC_ALL=C sort | sha256sum | awk -v path="$d" '{print path, $1}'
done
diff -u logs/protected-before.log logs/protected-after.log
```
