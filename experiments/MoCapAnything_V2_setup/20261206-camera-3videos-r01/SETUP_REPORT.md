# SETUP_REPORT — 20261206-MAV2-Camera-3Videos-R01

时间均为 Asia/Shanghai（UTC+8）。本文件随实验推进更新；以下为续跑时点 2026-12-07 00:06 的已核事实。

## 环境

- 本机：Windows 11 + WSL2 Ubuntu 22.04.5，machineId `c34a94d1-a57d-491d-88ca-f9259b1f5a6e`
- GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB
- 仓库：`/mnt/d/Projects/SSH/ican/MoCapAnything_V2`，HEAD `c99fb22…`（origin `phongdaot/MocapAnything`）
- Conda：`mocapanything_v2`，Python 3.10.22，PyTorch 2.9.0+cu128，CUDA 12.8 可用
- 主权重：`checkpoints/video2pos2rot_epoch60.pt`，SHA-256 `f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f`
- HF 缓存：`/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf`（RMBG-1.4 完整；dinov2-large 可用 safetensors 本地加载）
- Blender：Windows `C:\Program Files\Blender Foundation\Blender 4.5\blender.exe`（4.5.10 LTS）；Linux `/home/felix/blender-4.0.2-linux-x64/blender`（预处理可用；无头显示时部分 GL 渲染会失败）
- FFmpeg：imageio-ffmpeg 捆绑二进制（系统 PATH 无 ffprobe）

## 输入

原始只读：`dancingbox/Assets/Camera` 三段。标准化到本轮 `inputs/normalized/`：`transpose=2`，不缩放不降帧不截断，OpenCV 核验帧数 371 / 411 / 362，分辨率 1080×1920。

## 骨架

选用 Box2Unimate_A 22 关节人形，命名 `Mannequin22`。证据：`rig/RIG_AUDIT.md`、`RIG_AUDIT_box2.json`。Superhero 65 骨未采用。

## 关键补丁

实验副本：`patches/inference/video2pose2rot.py`

- `MAX_SEQ_LEN`：301 → 512（覆盖 411 帧）
- `check_and_clean_output_dir`：默认 `MOCAP_SKIP_CLEAN=1` 跳过破坏性删除；且拒绝清理非本实验路径
- Diff：`patches/video2pose2rot.py.diff`

## Custom Rig 预处理

- 工作区：`preprocessing/work/`（DATA_ROOT / ZOO_ROOT / videos）
- 已完成：fix_fbx、extract_char、align、12 yaw BVH、extract_pose、species_info、scale_cache
- 参考特征快路径：1 帧 PNG + `preprocess_image_only` → `npz_train_image_only/.../y0.npz`，`image_embed` shape `(1,257,1024)`（与官方 demo「仅需第 0 帧参考特征」一致）
- 另有 `resume_from_stage6` 的全量 `render_bvh_videos_fast` 仍在跑（12 视角参考渲染）；与冒烟并发占 GPU，续跑阶段只监视、不开第三任务

## 冒烟（已收束）

- 配置：`config/inference_smoke.yaml`，输入 `Mannequin22#smoke32.mp4`（32 帧）
- 结束：2026-12-06 23:52:34 Asia/Shanghai，EXIT=0，verification `PASS`（pose/rot/bvh 均为 32 帧）
- 产物：pose/rot6d npy、BVH、camera/side/image 骨架预览 mp4；`final.mp4` 存在
- 非致命：缺 `pose_compare_front.mp4` 导致四联 hstack 失败，分视角视频仍保留
- Wild mode 日志中 MPJPE 0.0 为占位，不是精度指标
- **冒烟成功 ≠ 三视频完整成功**

## 完整视频（串行）

- 2026-12-07 00:04:48 启动 video01：日志确认 `Mannequin22#video01: 371 frames -> 推理`，ckpt `video2pos2rot_epoch60.pt`
- video02 / video03 未启动；禁止与 video01 并发
- 预处理全量 12 视角 `render_bvh_videos_fast`：Linux Blender EEVEE/EGL SIGABRT 失败；核心 zoo + 1 帧 DINOv2 参考特征仍可用

## 代理与下载

官方 Hugging Face 经本机代理 `127.0.0.1:7890`；未用非官方镜像。已补装 `sentencepiece==0.2.3`（species_info T5 需要）。

## 未改动的禁区

未写入/覆盖：原始 Camera 视频、原始 FBX 源、`dancingbox`、`unimate`、`Box2Unimate_A`、r05 及其他既有实验目录。未调度 Kimi。未训练、未改预训练结构。

## 主机级改动（实验目录外）— 2026-12-07 00:15 起

| 改动 | 路径 | 备份 / 回滚 |
|---|---|---|
| WSL 内存上限 | `C:\Users\felix\.wslconfig` | 原文件备份 `C:\Users\felix\.wslconfig.bak-20261207-mav2`（原 mtime 2026-08-25 17:27，SHA-256 `7db26b3e…d555`）；新文件 SHA-256 `7972ec25…bf15`。回滚：用备份覆盖后 `wsl --shutdown` |
| WSL 重启 | `wsl --shutdown`（00:16） | 使 12GB 生效；当时无其他 WSL 任务在跑（video01 首跑已被 kill） |
| WSL SSH 配置 | 新建 `/home/felix/.ssh/config`（仅 autodl5090 块）、复制 `/home/felix/.ssh/autodl_5090`（自 Windows `~/.ssh`，chmod 600） | 此前 WSL 无 `~/.ssh/config`；回滚即删除这两个文件。Windows 侧 `.ssh/config` 未改 |

`.wslconfig` diff（备份 → 现）：

```diff
 [wsl2]
 networkingMode=mirrored
 dnsTunneling=true
 autoProxy=true
+memory=12GB
+swap=8GB
```
（另：原文件无末尾换行、新文件 CRLF/LF 由 PowerShell 写出，内容仅新增两行。）

原因：video01 首次完整推理在 WSL 默认 ~7.6 GiB 内存下被 Linux OOM killer 杀死（详见 `OOM_INCIDENT_video01.md`）。主机物理内存约 15.6 GiB。

## 实施者说明（Codex 配额）

2026-12-06 22:56 至 2026-12-07 00:25 期间，因 Codex 配额耗尽，本实验的脚本编写、预处理、冒烟、video01 启动与故障排查均由执行代理手工完成（经 box 编写脚本 → 复制到本机 → WSL 执行），未使用 Codex，也未使用 agy 做实现。Master 于 00:25 告知 Codex 配额已恢复；此后恢复 Codex 为默认实施/审查者（GPU 任务 `codex exec -s danger-full-access`，只读检查 `-s read-only`），agy 仅做交叉核查。

## video01 尝试记录

1. 00:04:48 首跑：WSL 7.6 GiB，`Killed`（OOM killer），无产物
2. 00:18:12 重跑（WSL 12GB）：DINOv2 特征 `(371,257,1024)` 成功；v2p 前向 cross-attn matmul 报 `RuntimeError: CUDA driver error: device not ready`，失败 1/0；日志存 `logs/video01/infer_cuda_device_not_ready_20261207-0021.log`。事后 CUDA matmul 自检通过
3. 00:25:28 第三次（同配置，不截断）：运行中
