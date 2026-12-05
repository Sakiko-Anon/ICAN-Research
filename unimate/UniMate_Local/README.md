# UniMate_Local — UniMate 本机（Windows + WSL2）工作区

本工作区由 AutoDL RTX 5090 服务器（`autodl5090`，原工程 `/root/autodl-tmp/unimate_repro/`，**服务器原文件未做任何修改/删除**）迁移而来，用于在 Windows 本机通过 WSL2 调用 RTX 5060 Laptop GPU 复现 UniMate 推理，并测试自定义 FBX 角色（远坂凛 / Tohsaka Rin）的动作生成。

## 硬件与软件环境

| 项目 | 本机 | 远程对照（AutoDL） |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop（8 GB，sm_120 Blackwell） | RTX 5090（32 GB，sm_120） |
| 驱动 | 616.56（CUDA UMD 13.4） | 615.65.06 |
| OS | Windows 11 + WSL2 Ubuntu-22.04 | Ubuntu（AutoDL 镜像） |
| Python | 3.10（WSL conda env `unimate`） | 3.10（conda env `unimate5090`） |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |

注意：Agent 执行环境（Git Bash）中 `nvidia-smi` 会因 NVML 初始化失败报错，这是执行环境隔离所致，不代表本机无 GPU。真实 GPU 检测请在 WSL2 中运行 `nvidia-smi`。

## 目录结构

```
UniMate_Local/
├── UniMate/                  # UniMate 源码（CRLF/依赖已修复的复现版，与原仓库一致）
│   ├── unimate/              # 模型、推理、数据集代码
│   ├── data_process/         # rig 预处理、动画导出流水线（内含 Blender bpy 调用）
│   ├── scripts/              # run_animate_motion.sh 等
│   ├── assets/examples/      # 官方示例资产（eagle / shark / unitree_go2，含 cond.npy）
│   └── outputs/unimate_uniml3d_f60_v3/   # 实验目录：config.json + dataset_stats.npy
│                                         #          + checkpoints/checkpoint_step_150000.pt
├── models/
│   ├── config.json           # 实验配置原件（text_encoder 指向服务器名）
│   ├── dataset_stats.npy     # 归一化统计
│   └── flan-t5-base/         # T5 文本编码器权重（config/safetensors/tokenizer）
├── provided_models/          # 用户提供的原始 FBX + 全部贴图（未修改）
│   └── TohsakaRin/Art_TohsakaRin_00.fbx 等 43 个文件
├── assets/tohsaka_rin/       # Rin 预处理与生成产物（详见 LOCAL_FBX_TEST_REPORT.md）
│   ├── Art_TohsakaRin_00_simplified.fbx   # 321→22 关节简化 FBX（非破坏，原文件在上级目录）
│   ├── tohsaka_rin/                       # canonical 资产（.glb / cond.npy / annotation.json）
│   ├── samples/                           # 远程 5090 生成：motions/ animations/ animated/
│   ├── samples_local/                     # 本机 5060 生成（与远程同 seed，逐文件对应）
│   ├── review_frames/                     # 蒙皮网格/骨架关键帧渲染图（质量审查）
│   ├── rin_original_bones.txt             # 原始 321 骨骼清单
│   └── inference_remote.log               # 远程推理完整日志
├── assets/dinosaurs/         # 恐龙包 6 模型：<key>/ canonical + <key>_samples/ 生成产物
├── assets/bird/              # 鸟模型（bird/ + bird_samples/）
├── assets/animals/           # 动物包 12 模型（同上）
├── assets/review_frames_batch/  # 19 模型批量生成审查帧（26 组，BATCH_GENERATION_REPORT.md）
├── artifacts/                # 上一阶段复现产物（eagle/shark/go2/cross_skeleton/custom_rig 的 npy/mp4/glb/fbx）
├── reports/                  # 上一阶段 7 份中文复现报告
├── logs/                     # 复现日志 + logs/local/ 本机推理日志
├── scripts/                  # 复现阶段脚本
├── tools/
│   ├── run_local_test.sh     # ★ 本机一键推理（WSL2 内运行）：eagle 冒烟 / rin 全量 / export
│   ├── run_rin_test.sh       # 远程 5090 一键推理（服务器 /root/autodl-tmp/rin/ 留有副本）
│   ├── simplify_rin_fbx.py   # Blender 骨骼简化脚本（321→22，权重合并）
│   ├── batch_generate.py     # ★ 19 模型批量生成驱动（preprocess/sample/export 三阶段）
│   └── preprocess_local.sh   # 单模型本地 rig_preprocess 包装
└── README.md / LOCAL_FBX_TEST_REPORT.md / ARTIFACT_MANIFEST.csv / TEST_MATRIX.csv
```

## 运行方式（WSL2）

```bash
# 一次性环境准备（已完成可跳过）
wsl -d Ubuntu-22.04
source ~/miniconda3/etc/profile.d/conda.sh && conda activate unimate
nvidia-smi                      # 确认 RTX 5060 可见

cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/tools

# Eagle 冒烟测试（1 prompt × 1 rep，验证 GPU 推理链路）
bash run_local_test.sh eagle

# Rin 全量测试（3 prompts × 3 reps，自动记录耗时与显存峰值）
bash run_local_test.sh rin

# 动画导出（.npy → .glb/.fbx/mp4；上一步结束会提示具体命令）
bash run_local_test.sh export /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/assets/tohsaka_rin/samples_local
```

推理配置：checkpoint `checkpoint_step_150000.pt`（UniML3D f60 v3），`--seed 42`，每条 60 帧、batch=1。

## 与远程环境的差异

- 文本编码器：本机 `config.json` 中 `text_encoder_version` 已改为本地路径
  `/mnt/d/.../models/flan-t5-base`（服务器版指向 `google/flan-t5-base` 走 HF 缓存），并设
  `HF_HUB_OFFLINE=1`，完全离线加载。
- 其余代码、权重、随机种子与远程一致。

## 审阅产物

所有 `.glb` / `.fbx` 动画可用 **Blender 4.0+** 直接打开（`File → Import`）。产物绝对路径清单见
`LOCAL_FBX_TEST_REPORT.md` 末尾的"产物路径清单"一节。
