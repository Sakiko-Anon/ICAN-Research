# 实际运行命令

以下命令均在 Windows 项目根目录 `D:\Projects\SSH\ican` 发起，实际计算在本机 WSL `Ubuntu-22.04` 的 RTX 5060 Laptop GPU 上完成。所有本轮写入都在 `experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01`。

## 1. 准备输入与确定性线性对照

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/prepare_inputs.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/prepare_inputs.log 2>&1'
```

## 2. 模型、反事实与文本对照

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/run_models.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/run_models_driver.log 2>&1'
```

`scripts/run_models.sh` 保存了每次推理的完整参数。模型为既有 `checkpoint_step_150000.pt`，60 帧、CFG 3.0、50 步固定 Euler、seed 42/43。原始和对齐模式都使用 `--inbetween --keep_frames 0,-1 --gt_start_frame 0 --only_save_motion`。脚本只跳过 `performance.json` 中 `status=completed` 的单元，失败项会重跑。

## 3. 数值分析、GLB 导出和实际蒙皮审计

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/analyze.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/analyze.log 2>&1'

wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/prepare_exports.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/prepare_exports.log 2>&1'

wsl.exe -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/export_glbs.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/export_glbs_driver.log 2>&1'

wsl.exe -d Ubuntu-22.04 -- bash -lc 'export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/tmp && blender -b --factory-startup --python-exit-code 1 --python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/audit_skins.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/audit_skins.log 2>&1'
```

## 4. 同镜头视频与总验证

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/render_comparisons.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/render_comparisons.log 2>&1'

wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/verify.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/verify.log 2>&1'
```

## 5. 一键最终化与报告

第 3–4 步及报告生成也可由本轮实际使用的驱动连续完成：

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/scripts/finalize.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/logs/finalize_driver.log 2>&1'
```

早期入口/断言失败没有被隐藏：相应 `performance.json` 已被同一输出单元的成功重跑更新，终端日志以最终成功版本为准；受整段落地影响的 v1 输出和日志保留在 `superseded/`。没有训练、安装、下载、远端 GPU 或付费调用。
