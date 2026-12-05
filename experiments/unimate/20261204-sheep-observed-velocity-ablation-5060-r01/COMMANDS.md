# 实际运行与复现命令

所有命令从 Windows 项目根目录 `D:\Projects\SSH\ican` 发起；计算只使用既有 WSL `Ubuntu-22.04`、RTX 5060 Laptop GPU、Blender 4.0.2 和本地权重。所有本轮写入均在 `experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01`。脚本启用离线模式，不训练、安装或下载。

## 1. 五帧稀疏包、RIFKE 特征与 PCHIP 观察速度

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/prepare_inputs.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/prepare_inputs.log 2>&1'
```

`PREREGISTERED_CRITERIA.md` 在采样前写入。输入脚本断言 Z 特征与上一轮 D 特征逐位一致，并生成 `references/estimated_observed_velocities.npz`。

## 2. Z/E seed 42/43 与两组反事实

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/run_models.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/run_models_driver.log 2>&1'
```

两组均为 `--inbetween --keep_frames 0,19,28,39,-1 --gt_start_frame 0 --only_save_motion`、batch 1、repetition 1；CFG 3.0、50 次固定 Euler 去噪、prompt `A sheep jumps up.`、seed 42/43。每个反事实使用 seed42。已完成的 `performance.json` 会跳过，失败日志保留。

## 3. 输入等同性、逐关节速度与上一轮一致性审计

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/analyze.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/analyze.log 2>&1'
```

## 4. 导出 manifest 与实际 GLB

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/prepare_exports.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/prepare_exports.log 2>&1 && bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/export_glbs.sh > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/export_glbs_driver.log 2>&1'
```

导出使用项目既有 `scripts/run_animate_motion.sh`，没有修改其代码。`exports/jobs.json` 列出合成参考和 Z/E 四样本，共五个单元。

## 5. Blender 重导入逐帧蒙皮评估

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/tmp && blender -b --factory-startup --python-exit-code 1 --python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/audit_skins.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/audit_skins.log 2>&1'
```

## 6. 同镜头实际蒙皮对照 MP4 与关键帧

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate && export PYTHONPATH=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/mpl TMPDIR=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/tmp XDG_CACHE_HOME=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/cache && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/render_comparisons.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/render_comparisons.log 2>&1'
```

## 7. 最终技术验证

人工查看实际蒙皮 MP4/关键帧后，将逐 seed 视觉结论写入 `visual_review.json`，并撰写 `REPORT_zh.md`。以下命令完整解码全部 MP4、复核关键图片、GLB、CSV、输入等同性、反事实、权重和文件哈希：

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc 'export PYTHONDONTWRITEBYTECODE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/scripts/verify.py > /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/logs/verify.log 2>&1'
```

首次 Z42 在模型采样第 0 步因新增“观察速度必须等于本组目标”断言退出；原因是第一版让速度随噪声路径混合，而上一轮实际每步固定物理零速。失败保留于 `logs/failures/z_42_velocity_blend_assert_v1/`；随后恢复上一轮固定方式，仅把 E 的目标改为估计速度并重跑。首次 E42 又在模型调用前因审计把 60 帧与 5 帧估计值比较而退出，保留于 `logs/failures/e_42_observed_frame_index_v1/`；修正审计索引后继续，采样算法未变。没有删除失败记录或用其充当质量样本。
