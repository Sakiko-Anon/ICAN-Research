# DancingBox 环境搭建报告（SETUP_REPORT）

日期：2026-11-22
执行环境：Windows 10 + WSL2 (Ubuntu 22.04)，工作区 `D:\Projects\SSH\ican\dancingbox`（WSL 内 `/mnt/d/Projects/SSH/ican/dancingbox`）

## 1. 硬件与驱动

| 项目 | 实际值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU（Blackwell, sm_120, compute capability 12.0） |
| 显存 | 8151 MiB（Windows 桌面常驻占用约 3.1 GB，可用约 5 GB） |
| 内存（WSL） | 7 GB |
| 驱动 | 615.65.06（WSL 内 `nvidia-smi` 正常；Windows 端 NVML 报错不影响 WSL） |
| CUDA UMD | 13.4 |
| WSL | Ubuntu-22.04，WSL2 |
| Conda | 24.11.1（`~/miniconda3`） |

注：任务书称 "RTX 5060"，实际为 RTX 5060 **Laptop** GPU，架构相同（sm_120），方案一致。

## 2. 关键兼容性决策：PyTorch / CUDA 版本

RTX 5060（sm_120）只能运行在 **CUDA 12.8+** 构建的 PyTorch 上，官方 environment.yml 完全不可用：

| 环境 | 官方配置 | 实际采用 |
|---|---|---|
| `s2motion` (MoGen) | Python 3.7 + PyTorch 1.13.1 + CUDA 11.7 | Python 3.10 + **PyTorch 2.14.1+cu130**（支持 sm_120） |
| `s1bbox` (MoCap) | Python 3.10 + PyTorch 2.7.0（cu126，不支持 sm_120） | Python 3.10 + **PyTorch 2.14.1+cu130** |

GPU 验证：`torch.cuda.is_available()=True`，`get_device_capability()=(12, 0)`，扩散采样、SAM2、CoTracker、Pi3 均真实在 GPU 推理。

下载速度说明：`download.pytorch.org` 经本机代理仅 ~100 KB/s，PyPI（files.pythonhosted.org）直连约 12 MB/s，故两个环境均用 PyPI 默认源（实际解析为 cu130 构建，支持 sm_120）。HuggingFace 直连不可用；`hf-mirror.com` 镜像单流约 400 KB/s，8 路分段并行约 2.5 MB/s。

## 3. 安装命令（复现用）

```bash
# ---- MoGen 环境（脚本 install_s2motion_deps.sh） ----
conda create -n s2motion python=3.10 -y
conda activate s2motion
pip install torch torchvision                 # 解析为 2.14.1+cu130
pip install "numpy<2" smplx==0.1.28 trimesh matplotlib==3.7.5 spacy \
            imageio imageio-ffmpeg moviepy==1.0.3 scipy tqdm
pip install --no-build-isolation chumpy==0.70  # 隔离构建会失败（缺 pip）
pip install git+https://github.com/openai/CLIP.git   # MDM 文本编码器
conda install -n s2motion -y -c conda-forge ffmpeg # matplotlib 动画导出 mp4
# numpy 兼容垫片（见第 4 节）
cp sitecustomize.py ~/miniconda3/envs/s2motion/lib/python3.10/site-packages/

# ---- MoCap 环境（脚本 install_s1bbox.sh） ----
conda create -n s1bbox python=3.10 -y
conda activate s1bbox
pip install torch torchvision
pip install numpy==1.26.4 opencv-python open3d==0.19.0 gradio==5.33.1 \
            hydra-core omegaconf iopath tqdm matplotlib pillow scipy \
            scikit-image plyfile safetensors huggingface_hub einops \
            imageio imageio-ffmpeg ffmpy flow-vis
pip install -e DancingBox/step1_bbox/sam2
pip install -e DancingBox/step1_bbox/co-tracker
```

## 4. 兼容性修改清单（均标注 `compat fix`，不改核心模型逻辑）

| 文件 | 修改 | 原因 |
|---|---|---|
| `s2motion` 环境 `site-packages/sitecustomize.py`（非仓库文件，工作区有副本） | 恢复 `np.float/int/bool/object/complex/long/unicode/str` 别名 | MDM 系旧代码 + chumpy 在 NumPy ≥1.24 的导入兼容，避免改动 10+ 处源码 |
| `step2_motion/data_loaders/humanml/utils/plot_script.py` | `ax.lines=[]`/`ax.collections=[]` → `remove()` 循环（2 处）；`p3.Axes3D(fig)` → `fig.add_subplot(111, projection='3d')`（2 处） | matplotlib ≥3.7 属性只读；Axes3D(fig) 不再自动注册，否则输出全空白 mp4 |
| `step1_bbox/sam2/testSAM2.py` | SAM2 权重路径改为相对脚本目录（可用环境变量 `SAM2_CHECKPOINT` 覆盖） | 原硬编码 `/home/yhc/...` |
| `step1_bbox/sam2/gradio_minimal.py` | 同上 | 同上 |
| `step1_bbox/run_single_video.py` | `python_path` 指向本机 s1bbox 解释器（可用 `S1BBOX_PYTHON` 覆盖）；CoTracker 调用增加 `--checkpoint co-tracker/checkpoints/scaled_offline.pth` | 原硬编码 `/home/yhc/...`；缺省会走 torch.hub 在线下载 |
| `step1_bbox/pcds2bboxs.py` | `--save_vis` 由 `type=bool` 改为 str2bool | `type=bool` 使 `"False"` 解析为 `True`，WSL 无 EGL 时触发 OffscreenRenderer 段错误 |

## 5. 预训练模型（脚本 dl_sam2.sh / install_ckpts.sh / dl_pi3_parallel.sh）

| 模型 | 位置 | 大小 | 来源 |
|---|---|---|---|
| DancingBox MoGen | `step2_motion/ckpt/model.pt` | 167 MB | Google Drive（gdown） |
| SAM2 large（实际使用） | `step1_bbox/sam2/checkpoints/sam2.1_hiera_large.pt` | 857 MB | Meta 官方 |
| SAM2 tiny/small/base+ | 同目录 | 149/176/309 MB | Meta 官方（备用） |
| CoTracker3 offline（实际使用） | `step1_bbox/co-tracker/checkpoints/scaled_offline.pth` | 97 MB | HF facebook/cotracker3 |
| CoTracker3 online | 同目录 | 97 MB | 同上（备用） |
| Pi3 | `step1_bbox/Pi3/model.safetensors`（`--ckpt` 传入） | 3.83 GB（字节数校验一致） | hf-mirror 镜像（yyfz233/Pi3），8 路分段下载 |
| CLIP ViT-B/32 | `~/.cache/clip/ViT-B-32.pt` | 338 MB | OpenAI Azure（clip.load 自动下载并校验哈希） |

## 6. 资源约束与降载说明（重要）

1. **系统卡死事件与对策**：首次 Pi3 尝试（interval=1，123 帧）叠加多路后台下载，耗尽 WSL 7 GB 内存导致系统卡死重启。此后所有重负载任务串行执行。
2. **Pi3 帧数降载**：Pi3 解码器全局注意力随帧数二次增长，且本机无 CUDA RoPE2D 扩展（日志：`cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead`）。62 帧 45 min 未完成；改为 interval=4（30 帧）后 95 s 完成。官方 interval=1 建议在 24 GB 级 GPU（如 RTX 4090）上运行。
3. **SAM2 标注方式**：官方流程用 Gradio 网页人工点击（`sam2/gradio_minimal.py`，`run_single_video.py` 会阻塞等待 `clicks.json`）。本测试为可复现，直接按 README Note2 的规则脚本化生成 `clicks.json`（obj0=地面、obj1=躯干、obj2=右臂，正样本点互为他部件负样本）。如需人工标注：先运行 `run_mocap_pi3.sh`，再运行 `python sam2/gradio_minimal.py --work-dir ../results/working_dir_008593amraiseArm --debug`，在浏览器中点击后保存，随后运行其余阶段。
4. **Open3D 离屏渲染**：WSL2 无 EGL，`--save_vis` 保持 False；如需可视化可在有 GL 的环境运行。
5. `run_single_video.py` 已修补可直接使用（预置 clicks.json 时将其 `run_labeling` 置 False 即可全自动）。

## 7. RTX 4090 云服务器复现要点

- 第 3 节命令同样适用（PyPI 默认源 torch 即可；sm_90 亦被 cu130 构建支持）。
- 24 GB 显存下 Pi3 可用官方 interval=1（123 帧）运行；pcds2bboxs 的 `--save_vis` 在有 EGL 的环境可开启。
- 模型下载脚本均可直接复用（`dl_sam2.sh`、`dl_pi3_parallel.sh`、`install_ckpts.sh`）。
