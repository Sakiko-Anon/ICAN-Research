# COMMANDS — 20261206-MAV2-Camera-3Videos-R01

时间 Asia/Shanghai。下列为可复现命令摘要；以本机实验目录为准。

## 环境

```bash
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
export PYTHONPATH=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
export MOCAP_SKIP_CLEAN=1
```

## 输入标准化

```bash
python scripts/normalize_inputs.py
```

## 骨架审计（Windows Blender）

```powershell
powershell -NoProfile -File scripts/run_rig_audit.ps1
python scripts/summarize_rig.py
```

## 推理补丁

```bash
python scripts/patch_inference.py
# 产物：patches/inference/video2pose2rot.py 与 patches/video2pose2rot.py.diff
```

## Custom Rig 预处理（节选）

```bash
export BLENDER=/home/felix/blender-4.0.2-linux-x64/blender
export DATA_ROOT=.../preprocessing/work/Truebone_Z-OO
export ZOO_ROOT=.../preprocessing/work/zoo
export VIDEO_ROOT=.../preprocessing/work/videos
bash examples/custom_rig/run.sh Mannequin22
# 若卡在 T5：pip install sentencepiece -i https://pypi.org/simple
# 若 extract_bvh_pose 找不到 ./zoo：ln -sfn $ZOO_ROOT $REPO/zoo
```

## 1 帧参考特征（快路径）

```powershell
powershell -NoProfile -File scripts/render_one_ref.ps1
```

```bash
bash scripts/encode_ref.sh
```

## 冒烟

```bash
bash scripts/run_smoke2.sh
# 使用 config/inference_smoke.yaml + patches/inference/video2pose2rot.py
```

## 监视

```bash
python3 scripts/watch_jobs.py
```

## 三视频完整推理（待冒烟与预处理 GPU 任务结束后串行）

待写入具体命令；原则：每次只跑一个视频目录/配置，确认 371/411/362，记录显存与日志。

## 完整视频串行推理（2026-12-07 00:04 起）

每次只跑一个视频。配置由 `scripts/prepare_full_videos.py` 生成。

```bash
# video01 期望 371 帧
nohup bash scripts/run_video01.sh > logs/video01/nohup.log 2>&1 &
# 核验
python scripts/verify_full_video.py video01 371

# video02 期望 411；video03 期望 362 —— 仅在上一视频 PASS 后启动
# bash scripts/run_video02.sh / run_video03.sh（同构）
```

`run_video0N.sh` 使用：`patches/inference/video2pose2rot.py` + `config/inference_video0N.yaml` + Setting A `video2pos2rot_epoch60.pt`，`MOCAP_SKIP_CLEAN=1`。

## 实施者说明

00:25 前所有命令由执行代理手工下发（Codex 配额耗尽期间，未用 agy 代替实现）。00:25 起 Codex 恢复为默认实施者，agy 仅交叉核查。

## 主机级（实验目录外）

```powershell
Copy-Item $env:USERPROFILE\.wslconfig $env:USERPROFILE\.wslconfig.bak-20261207-mav2
# 追加 memory=12GB / swap=8GB
wsl --shutdown
```
回滚：`Copy-Item .wslconfig.bak-20261207-mav2 .wslconfig -Force; wsl --shutdown`
