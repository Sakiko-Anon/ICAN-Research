# 实际运行与复现命令

所有命令从 Windows 项目根目录 `D:\Projects\SSH\ican` 发起；计算只使用既有 WSL `Ubuntu-22.04`、RTX 5060 Laptop GPU、Blender 4.0.2 和本地权重。所有本轮写入均在 `experiments/unimate/20261204-sheep-natural-jump-5060-r01`。脚本启用离线模式，不训练、安装或下载。

## 1. 静态 SheepChain、独立稀疏包、参考与 C

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/prepare_inputs.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/prepare_inputs.log 2>&1'
```

## 2. A/B seed 42/43 与反事实

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/run_models.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/run_models_driver.log 2>&1'
```

`scripts/run_models.sh` 内保存了完整参数：A `--keep_frames 0,-1`，B `--keep_frames 0,28,-1`，均为 `--inbetween --gt_start_frame 0 --only_save_motion`、batch 1、repetition 1。CFG 使用实验既有默认 3.0，manifest 中实际记录为 3.0。已完成的 `performance.json` 会跳过，失败日志会保留。

## 3. B 不合格后的 D 五帧模型组

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'RUN_D=1 bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/run_models.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/run_d_driver.log 2>&1'
```

D 使用 `--keep_frames 0,19,28,39,-1`。随后制作只用同五稀疏姿态的确定性 D linear/smoothstep 对照：

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/make_stage_controls.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/make_stage_controls.log 2>&1'
```

## 4. 内部审计、导出 manifest 与实际 GLB

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/analyze.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/analyze.log 2>&1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/prepare_exports.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/prepare_exports.log 2>&1 && bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/export_glbs.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/export_glbs_driver.log 2>&1'
```

导出使用项目既有 `scripts/run_animate_motion.sh`，没有修改其代码。`exports/jobs.json` 列出参考、A/B/D 模型、C/D 确定性全部 11 个单元。

## 5. Blender 重导入逐帧蒙皮评估

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/tmp && blender -b --factory-startup --python-exit-code 1 --python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/audit_skins.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/audit_skins.log 2>&1'
```

## 6. 同镜头实际蒙皮视频与关键帧

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/mpl TMPDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/tmp XDG_CACHE_HOME=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/cache && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/render_comparisons.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/render_comparisons.log 2>&1'
```

## 7. 最佳项、报告与总验证

`visual_review.json` 记录实际蒙皮视觉结论；以下命令检查最佳项满足预登记数值判据，再生成中文报告并完整解码全部 MP4、复核哈希：

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'export PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/select_best.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/select_best.log 2>&1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/generate_report.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/generate_report.log 2>&1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/scripts/verify.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01/logs/verify.log 2>&1'
```

首次 A42 在模型计算前因全通道观察断言错误退出，保留于 `logs/failures/a_42_observation_assert_v1/`；修正为位置/旋转匹配 blend、速度单独为零后重跑。没有删除失败样本来提高质量结论。
