# 01_ENVIRONMENT — 环境检查与依赖分析

> 状态说明：本工程的**目标执行环境**是 AutoDL 云服务器（RTX 5090 32GB），
> 但当前工程是在一台无可用 GPU 的 Windows 工作机上准备的（`nvidia-smi` 报
> NVML 初始化错误，无 PyTorch/CUDA）。因此本报告分两部分：
> **A. 本机实测**（准备阶段真实执行的结果）与 **B. RTX 5090 依赖适配方案**
> （基于官方 requirements.txt 的逐条分析，待服务器实测确认）。
> 没有任何虚构的服务器实测数据。

## A. 本机实测记录（工程准备机）

| 项 | 实测结果 |
|---|---|
| OS | Windows（Git Bash 环境） |
| GPU | 不可用（`nvidia-smi`: Failed to initialize NVML: Unknown Error） |
| Python | 3.12.16（Kimi Work 托管运行时；**非**项目环境） |
| PyTorch | 未安装 |
| Git | 2.47.1.windows.1 |
| 网络：GitHub 直连 | **失败**（`git clone https://github.com/...` → Connection was reset） |
| 网络：gh-proxy.com | DNS 无法解析 |
| 网络：githubfast.com 镜像 | **成功**（仓库由此镜像克隆） |
| 网络：huggingface.co / hf-mirror.com | 未在工作机测试；脚本内置自动探测切换 |

**已完成的准备性验证（真实执行）：**
- 克隆官方仓库并记录 `git commit b78c7807df7cf4231d4e67f8d0ece29c5e11025b`（2026-10-07）；
- 解析了三个示例资产的 `cond.npy` / `summary.json`（Eagle 51 关节、Go2 18、Shark 16）；
- `scripts/verify_outputs.py` 用合成 fixture 实测：能正确判定合法 motion、静止 motion、异常 GLB、mp4 头（见 `logs/` 无记录，测试在工作机临时目录完成并已清理）；
- 全部 6 个 shell 脚本通过 `bash -n` 语法检查。

## B. RTX 5090（Blackwell sm_120）依赖适配

### B.1 官方基线（requirements.txt）

- Python 3.10、CUDA 12.4、`torch==2.5.1+cu124`、`torchvision==0.20.1+cu124`；
- `bpy==4.0.0`（cp310，Blender 官方 wheel index；4.1+ 放弃 py3.10，4.2+ 改 EEVEE API）；
- `torch-geometric==2.7.0`、`torchdiffeq==0.2.5`、`transformers==5.16.1`、`sentencepiece==0.2.1`；
- git 依赖：`clip`（OpenAI CLIP）、`Motion`（Holden 风格动画库，setup.py 依赖 `pkg_resources`）；
- **安装约束**：先 `pip install "setuptools<81"`，再 `pip install -r requirements.txt --no-build-isolation`（setuptools≥81 删除 pkg_resources，隔离构建必失败）。

### B.2 与 RTX 5090 的冲突点与修改

| 包 | 官方 pin | 5090 适配 | 依据 |
|---|---|---|---|
| torch | 2.5.1+cu124 | **2.8.0+cu128** | cu124 wheel 无 sm_120 kernel，5090 上会报 “no kernel image available” 或全程 PTX JIT；cu128 线是官方首个完整支持 Blackwell 的稳定系列 |
| torchvision | 0.20.1+cu124 | **0.23.0+cu128** | 必须与 torch 同线，防止 pip 解析出异构组合把 torch 拖回 cu124 |
| 其余全部 | 不变 | 不变 | 与 CUDA kernel 无关；`bpy==4.0.0` 不跑 CUDA；`torch-geometric 2.7.0`/`torchdiffeq 0.2.5` 与 torch 2.8 API 兼容 |
| flash-attn | 默认不装 | **不装** | 预编译 wheel 滞后新 torch 线；推理路径用不到（captioner 才用），loader 会自动回退 SDPA |

修改落在 `UniMate/requirements-5090.txt`（**新增文件**，原始 `requirements.txt` 逐字节保留）。
若 torch 2.8.0+cu128 在该 AutoDL 镜像上失败，备选：`torch==2.9.x+cu128`（如已发布）或 nightly；必须记录实际验证结果后替换。

### B.3 建议环境（conda）

```bash
conda create -n unimate5090 python=3.10 -y
conda activate unimate5090
pip install "setuptools<81"
pip install -r requirements-5090.txt --no-build-isolation
export CONDA_ENV=unimate5090   # 官方包装脚本默认激活 unimate，必须覆盖
```

AutoDL 注意：
- 优先选已含 CUDA 12.8 驱动的 PyTorch 2.8 镜像再补装差异包，可省 10+ 分钟；
- Hugging Face 需走镜像：`export HF_ENDPOINT=https://hf-mirror.com`（`scripts/download_model.sh` 已内置自动探测）；
- `en-core-web-sm` 从 GitHub release 下载，网络不通时可用 pip 镜像源替代安装 `en-core-web-sm==3.8.0`。

### B.4 验收检查清单（在服务器执行）

`bash scripts/check_environment.sh` 自动完成并落盘 `logs/environment_check.log`：

- [ ] `nvidia-smi` 识别 RTX 5090，Driver CUDA ≥ 12.8
- [ ] `torch.cuda.get_device_capability()` == (12, 0)
- [ ] GPU 张量运算（4096×4096 matmul + Conv2d）数值有限 —— **实测通过才算 SUCCESS**
- [ ] `import bpy, torch_geometric, torchdiffeq, transformers` 全部成功
- [ ] `logs/pip_freeze.txt` 中 torch 显示 `2.8.0+cu128`

**状态更新（2026-11-21 服务器实测）：以上全部通过 ✅**
- `nvidia-smi`：RTX 5090 32607MiB，Driver 595.71.05；
- `check_environment.sh` 退出码 0：`compute capability: sm_120`，matmul 4096×4096 与 Conv2d 数值有限，
  结论行 `环境检查结论: SUCCESS`（`logs/environment_check.log`）；
- `pip_freeze.txt` 832 行：`torch==2.8.0+cu128`、`torchvision==0.23.0+cu128`、`bpy==4.0.0`（pip 模块，另装 Blender 4.0.2 二进制，见 C 节）。

## C. 服务器实测环境与安装记录（AutoDL，2026-11-21）

### C.1 实测环境

| 项 | 实测 |
|---|---|
| 实例 | autodl-container-1f734ea7eb-7ea5a2ea（bjb2 区） |
| GPU | RTX 5090 32607MiB，sm_120，driver 595.71.05 |
| 系统盘 | 30G（安装后余量约 2.4G——**很紧**，见 C.3） |
| 数据盘 /root/autodl-tmp | 50G（工程根目录，余量充足） |
| 内存 | 754Gi |

### C.2 安装过程关键事件（真实记录）

1. **pip 默认源 403**：AutoDL 镜像 aliyun 源在该实例不可用，先后切换清华源、腾讯源
   （最终 `mirrors.cloud.tencent.com`）；小文件正常，个别中等文件（sympy/pillow）多次断流，
   靠 pip `--retries` + 断点续传完成；
2. **GitHub 直连 443 间歇超时**：`git config --global url."https://githubfast.com/".insteadOf "https://github.com/"`
   后 CLIP / Motion 两个 git 依赖成功；`en-core-web-sm` 的 GitHub release wheel 改从 githubfast 下载到
   `wheels/` 并以 `file://` 引用（requirements-5090.txt 内注明，sha256=fc7b73d0…）；
3. **系统盘写满（Errno 28）**：pip 缓存 4.6G + 环境 6G + conda pkgs 1G，`pip cache purge` +
   `conda clean -a` 释放 4.85G 后完成；后续安装用 `PIP_NO_CACHE_DIR=1 TMPDIR=/root/autodl-tmp/tmp`；
4. **numpy wheel 文件名**：手动下载的 wheel 必须是完整 `{dist}-{ver}…-{platform}.whl` 命名，否则 pip 拒绝；
5. **T5 下载**：transformers 内建下载从 hf-mirror 拉取会挂起，改 `hf download google/flan-t5-base`
   （带重试循环）后成功（快照 12 文件，~4G 含全部框架格式）；
6. **CRLF 陷阱**：Windows 工作机（git autocrlf）克隆的仓库上传后所有 `.sh` 为 CRLF，
   Linux bash 直接报错——`find . -name "*.sh" -exec sed -i "s/\r$//" {} +` 全量修复；
7. **导出依赖 Blender 二进制**：stage-5 包装脚本硬编码 `blender -b -P`（pip bpy 模块不被它使用），
   从清华镜像安装 `blender-4.0.2-linux-x64.tar.xz` + `apt install libsm6 libxrender1 libxkbcommon0 libgl1 libegl1` 等；
8. **Blender python 缺包**：Blender 4.0 自带 cp310 与 conda 环境同版本，
   `export PYTHONPATH=$CONDA_PREFIX/lib/python3.10/site-packages` 后脚本内可 import loguru/numpy
   （已固化进 `scripts/common.sh` 的 `activate_conda`）。

### C.3 给后续复现者的建议

- 系统盘 30G 是最大瓶颈：尽早 `pip cache purge && conda clean -a`；或把 conda 装到数据盘；
- HF 缓存建议直接放数据盘：`export HF_HOME=/root/autodl-tmp/hf`（T5 缓存 4G）；
- 网络四件套：pip=腾讯/清华、HF=hf-mirror、git=githubfast、Blender=清华 tuna。
