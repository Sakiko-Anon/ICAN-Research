# 环境配置、模型权重与资源占用记录 (`ENVIRONMENT.md`)

> 记录日期：2026-12-22 ｜ 实验编号：`20261222-topx-semantic-encoding-r01`

---

## 一、硬件与操作系统

| 项目 | 实测配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU（`8151 MiB` 显存，Blackwell `sm_120`，驱动 `616.56`） |
| 运行系统 | Windows 11 + WSL2 `Ubuntu-22.04` |
| 系统内存 / 交换空间 | `11 GiB` RAM + `8.0 GiB` Swap |
| 磁盘可用空间 | WSL `/` 约 `864 GiB` 可用（含 Merged 权重后）；`D:\` 约 `227 GiB` 可用 |

---

## 二、隔离 Conda 环境

本轮新建独立环境 **`llm2vec`**（`/home/felix/miniconda3/envs/llm2vec`），未改动原有 `topx`、`unimate`、`s1bbox`、`s2motion` 环境。

| 环境 | 核心依赖版本 | 用途 |
|---|---|---|
| `llm2vec` | `Python 3.10.22`, `torch==2.8.0+cu128`, `transformers==4.44.2`, `peft==0.21.3`, `accelerate==1.15.0`, `bitsandbytes==0.51.0`, `llm2vec==0.2.3` | `LLM2Vec-Mistral-7B` 离线文本与关节语义编码（完整 `pip freeze` 见 `logs/pip_freeze_llm2vec.txt`） |
| `topx` | `Python 3.10`, `torch 2.8.0+cu128` | 冻结 `topx.pt` 动作生成与条件补全推理 |
| `s1bbox` | `cv2` + `raster.so` | 同步对比视频与联系表渲染 |
| `unimate` | `matplotlib` | 对比图表生成 |
| Blender | `/home/felix/bin/blender` `4.0.2` | `.blend` / `.glb` / `.fbx` 可编辑骨骼动画导出与回读核验 |

> **关键兼容修复（`encode_llm2vec.py`）：**
> 1. `accelerate>=1.15` 对单卡 `bitsandbytes` 模型调用 `dispatch_model` 时误触发 `model.to(0)` 报错；在加载钩子中按 `Params4bit`/`Int8Params` 类型检测并显式搬运非参数缓冲区（如 `rotary_emb.inv_freq`）及未量化权重至 `cuda:0`。
> 2. 从本地合并目录加载时强制设置 `l2v.model.config._name_or_path = "mistralai/Mistral-7B-Instruct-v0.2"`，确保 `LLM2Vec.prepare_for_tokenization()` 正确应用 `[INST] ... [/INST]` 包裹模板。
> 3. **低内存精确合并（`merge_mistral_lora.py`）：** `MistralEncoderModel` LoRA 键名为 `layers.*` 而 `MistralForCausalLM` 基础分片为 `model.layers.*`；脚本按分片在 `float32 -> bfloat16` 逐层精确叠加 `W_base + s_m (B_m A_m) + s_s (B_s A_s)`，避免在 4-bit 量化层上直接调用 `merge_and_unload()`。

---

## 三、模型权重与校验

| 组件 | 来源 | 本地路径 | 体积 / SHA256 核验 |
|---|---|---|---|
| `TopX` 主模型（冻结） | `Tevior/TopX-OOD` | `topx/models/topx.pt` | `280 MB`｜`f6d8e086235d1f99069cce47a2a7e5d59141a9442b7b5b2880937716b0ee405a` |
| `Mistral-7B-Instruct-v0.2` | ModelScope 官方镜像 `LLM-Research/Mistral-7B-Instruct-v0.2`（`gated=False`） | `topx/models/Mistral-7B-Instruct-v0.2/`（已 `.gitignore`） | 3 个 `.safetensors` 分片共 `14.48 GB`；与官方 Hugging Face LFS SHA256 逐位一致：<br>shard 1: `63654d601820b88b1fa8b4a98df5714f700fbc5b3df2cc4ecbabdced35096d31`<br>shard 2: `a42716540ecb2385d371f2109835921ff535406cac8fe8ff28f2f0b5fc7895bd`<br>shard 3: `5f86e15cb3ed9078e30ae6e72445e109d0e337d9cde59b9aeea4ce8e44e54a5d` |
| `LLM2Vec-Mistral-7B-Instruct-v2-mntp` | Hugging Face 公开仓库 | `/home/felix/hf-cache/mistral_llm2vec/LLM2Vec-Mistral-7B-Instruct-v2-mntp` | `83.9 MB`（`r=16, alpha=32`，224/224 目标层匹配） |
| `LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised` | Hugging Face 公开仓库 | `/home/felix/hf-cache/mistral_llm2vec/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised` | `83.9 MB`（`r=16, alpha=32`，224/224 目标层匹配） |
| 合并权重（`base + MNTP + SUP`） | `merge_mistral_lora.py` 本地生成 | `/home/felix/hf-cache/mistral_llm2vec/merged_llm2vec_mistral` | `~14 GB`（合并耗时 `597.3s`，`0` swap） |

> **下载网络说明：** WSL 经代理单流访问 Hugging Face 仅 `~90 KB/s`（32 并发 `~0.81 MB/s`）；改用 Windows 直连 ModelScope 官方镜像 6 并发分块下载实测稳定 **`4.82 ~ 4.92 MB/s`**，总下载耗时 `49m35s`（含 SHA256 校验）。

---

## 四、资源占用与耗时实测

| 阶段 | 模式 / 参数 | 耗时 | 峰值显存 | 峰值内存 (RSS) |
|---|---|---:|---:|---:|
| LoRA 分片合并 | CPU `f32 -> bf16`（3 分片） | `597.3s` | `0 MB` | 低（无 swap） |
| `LLM2Vec-Mistral-7B` 加载 | `nf4_gpu`（4-bit NF4） | `180.49s` | **`3967.2 MB`** | **`5708.7 MB`** |
| 38 条动作文本编码 | `nf4_gpu`（`bs=1`） | **`15.76s`**（`0.41s`/条） | `3967.2 MB` | `5708.7 MB` |
| 7 套骨架关节语义编码（281 关节 / 187 唯一） | `nf4_gpu`（`bs=1`） | **`16.22s`** | `3967.2 MB` | `5708.7 MB` |
| TopX 60 帧推理（X-Bot 52，`cfg=2.0`） | `topx` env，50 步 | `~22.8s`/条 | **`646.0 MB`** | — |
| TopX 60 帧推理（Sheep 24，`cfg=2.0`） | `topx` env，50 步 | `~9.4s`/条 | `~640 MB` | — |
| TopX 60 帧推理（Bird 55，`cfg=2.0`） | `topx` env，50 步 | `~23.3s`/条 | `~646 MB` | — |
| `bf16_cpu` 非量化参考编码 | CPU `bf16`（3 文本 + `viking_worker` 30 关节 / 28 唯一） | 加载 `22.19s`；3 文本 **`189.32s`**；`viking_worker` **`3260.73s`**（总耗时 `59m37s`） | `0 MB` | **`11126.9 MB`**（Swap `~924 MiB`） |

- **许可证核对：** `Mistral-7B-Instruct-v0.2` 为 Apache-2.0；`LLM2Vec` 代码与适配器为 MIT；TopX 权重及所有大模型缓存均已排除在 Git 提交之外，不包含任何 HF Token 或访问凭据。
