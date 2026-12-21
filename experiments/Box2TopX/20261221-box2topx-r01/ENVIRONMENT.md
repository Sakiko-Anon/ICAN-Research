# 运行环境与依赖记录 (`ENVIRONMENT.md`)

## 一、硬件与系统

- **宿主机：** Windows + WSL2 `Ubuntu-22.04`
- **GPU：** `NVIDIA GeForce RTX 5060 Laptop GPU`（8151 MiB，Blackwell Compute Capability `(12, 0)`）
- **驱动：** `616.56`
- **独立 Conda 环境：** `/home/felix/miniconda3/envs/topx`（未修改 `unimate` / `s1bbox` / `s2motion` / `mocapanything_v2`）

## 二、仓库与权重

- **源码：** `topx/TopX-OOD-Code`（https://github.com/CHDTevior/TopX-OOD-Code）
  - **Git commit：** `44d00199a7174747520786a0f418cb5a20d4aef5`
  - **许可：** MIT License
- **权重：** `topx/models/topx.pt`（软链至 `topx/TopX-OOD-Code/weights/topx.pt`）
  - **来源：** https://huggingface.co/Tevior/TopX-OOD
  - **大小：** `293,162,895` bytes（280 MB）
  - **SHA256：** `f6d8e086235d1f99069cce47a2a7e5d59141a9442b7b5b2880937716b0ee405a`（与 Hugging Face LFS 一致）
  - **许可：** CC BY-NC 4.0（严禁上传至 GitHub）
- **模型配置（来自 checkpoint）：**
  - 参数量：`73.28M`
  - `dim=512, depth=10, heads=8, in_channels=17, demo_frames=1, target_frames=240, fps=30`
  - `struct_feats=True, struct_world_rest=True, dir_bias=True, qk_norm=True, geo_bias=True, spec_rope=True, spec_rope_hks=True (k=8), temporal_rope=True (trope_base=700.0)`
  - `gains=[3.867547101351066, 2.943516881261983, 3.3212471860907744]`

## 三、Python 与关键依赖（`logs/pip_freeze_topx.txt`）

- Python `3.10.22`（通过本地 conda 包离线创建 `--offline`，避免代理 SSL 断流）
- **安装说明：** 由于本机代理访问 `download.pytorch.org` 实测仅约 200 KB/s，为避免耗时数小时下载 2.8 GB wheel，使用 `topx/scripts/bootstrap_topx_env.py` 按 `dist-info/RECORD` 将本地已验证兼容 Blackwell `sm_120` 的 `torch==2.8.0+cu128` 及其全部 28 个运行依赖**完整独立复制**至 `topx` 环境（无软链共享，零修改原 `unimate` 环境）。
- 核心版本：
  - `torch==2.8.0+cu128`（`cuda=True`, `cap=(12, 0)`）
  - `triton==3.4.0`
  - `numpy==2.2.6`
  - `scipy==1.15.3`
  - `pillow==12.2.0`
  - `nvidia-cudnn-cu12==9.10.2.21` / CUDA 12.8 runtime libs

## 四、LLM2Vec 8B 门禁核查结果

- `meta-llama/Meta-Llama-3-8B-Instruct` API 元数据返回 `200`，但下载端点 `resolve/main/config.json` 返回 **`HTTP/2 401`**（门禁模型）。
- 本机无 Hugging Face Token（`~/.cache/huggingface/token` 与 `/home/felix/hf-cache/token` 均不存在）。
- **合规处理：** 未尝试任何绕过手段，亦未购买远程算力。针对 X-Bot 52 的 `joint_sem.npy [52, 4096]`，改由官方预计算 Demo 中**精确同名/同解剖部位**的真实 LLM2Vec 向量映射构建（52/52 全覆盖）：
  - `demo/crawling_human`：42 个精确 Mixamo 关节（Hips/Spine/Shoulder/Arm/Hand/4指/右腿等）
  - `demo/viking_worker`：4 个左腿关节（`Left Thigh/Shin/Foot/Toe`）
  - `demo/stag`：左右拇指语义（覆盖 X-Bot 左右 `Thumb1/2/3` 共 6 个关节）
  - 完整来源逐关节记录于 `topx/cache/xbot52/xbot52_joint_sem_sources.json`。
- **条件控制提示词：** `T2–T4` 运动学控制实验统一使用全零文本嵌入 `zero_text_emb.npy`（`cfg_text=1.0`，无文本偏置干扰）；`T1` 原生对比额外测试了 `viking_worker/text_emb_2.npy` 与 `crawling_human/text_emb_1.npy`（`cfg_text=2.0`）。

## 五、官方 Demo 复现状态

- **12/12 全部通过**（`runs/official_demos/summary.json`）：
  - 涵盖 9 个官方骨架（`bat`, `bear`, `crawling_human`, `mech_striker`, `spider`, `stag`, `triceratops`, `viking_worker`, `wolf_lowpoly`）
  - 帧长范围：`26–200` 帧
  - `|direct - fk| max / s_rig`：`0.007–0.067`（全部远低于官方 `0.3` 警告阈值）
  - BVH 回读 FK 误差：`1.4e-8 ~ 7.1e-7 × s_rig`
  - 单条推理耗时（RTX 5060 8GB）：`15.6–34.2 s`
