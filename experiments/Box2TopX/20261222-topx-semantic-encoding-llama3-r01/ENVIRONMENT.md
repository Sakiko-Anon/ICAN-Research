# 环境配置、模型权重与资源占用记录 (`ENVIRONMENT.md`)

> 实验编号：`20261222-topx-semantic-encoding-llama3-r01` ｜ 日期：2026-12-22

## 一、硬件与隔离环境

- **GPU / OS / 内存：** RTX 5060 Laptop 8 GB（`sm_120`，驱动 `616.56`）｜ WSL2 `Ubuntu-22.04` ｜ `11 GiB` RAM + `8.0 GiB` Swap。
- **环境复用：** 沿用独立 `llm2vec`（`Python 3.10.22`, `torch==2.8.0+cu128`, `transformers==4.44.2`, `peft==0.21.3`, `accelerate==1.15.0`, `bitsandbytes==0.51.0`, `llm2vec==0.2.3`，详见 `logs/pip_freeze_llm2vec.txt`）、`topx`、`s1bbox`、`unimate`、`Blender 4.0.2`，均未修改原有环境。

## 二、模型权重与 SHA256 校验

| 组件 | 来源与授权 | 本地路径 | 体积 / SHA256（对照官方 HF LFS） |
|---|---|---|---|
| `TopX` 主模型（冻结） | `Tevior/TopX-OOD` | `topx/models/topx.pt` | `280 MB`｜`f6d8e086235d1f99069cce47a2a7e5d59141a9442b7b5b2880937716b0ee405a` |
| `Meta-Llama-3-8B-Instruct` | HF 门禁已通过（`HTTP 200`）；经 ModelScope 镜像加速下载并逐片校验 HF LFS SHA256 | `topx/models/Meta-Llama-3-8B-Instruct/`（已 `.gitignore`） | 4 分片共 `16.06 GB`：<br>1/4: `d8cf9c4d0dd972e1a2131bfe656235ee98221679711a3beef6d46dadf0f20b5c`<br>2/4: `8d4782b4a69ef03845159ce1a15e272aadaaf134dc138d68f616098e8531729c`<br>3/4: `3acdd690e65c24f42a24581b8467af98bd3ca357444580f8012aacd2bd607921`<br>4/4: `67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46` |
| `LLM2Vec-Meta-Llama-3-8B-Instruct-mntp` | Hugging Face 公开仓库 | `/home/felix/hf-cache/llama3_llm2vec/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp` | `161 MB`（`r=16, alpha=32`，224/224 层匹配） |
| `LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised` | Hugging Face 公开仓库 | `/home/felix/hf-cache/llama3_llm2vec/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised` | `161 MB`（`r=16, alpha=32`，224/224 层匹配，SHA256 `53f8f94ebdf3...`） |
| 合并权重（`base + MNTP + SUP`） | `merge_lora_shards.py` | `/home/felix/hf-cache/llama3_llm2vec/merged_llm2vec_llama3` | `~15 GB`（耗时 `450.0s`，无 swap） |

## 三、资源占用与耗时实测

| 阶段 | 模式 | 耗时 | 峰值显存 | 峰值内存 (RSS) |
|---|---|---:|---:|---:|
| LoRA 分片合并 | CPU `f32 -> bf16`（4 分片） | `450.0s` | `0 MB` | 低（无 swap） |
| `LLM2Vec-Llama-3-8B` 加载 | `nf4_gpu` | `168.55s` | **`4778.4 MB`** | **`5708.4 MB`** |
| 38 条动作文本编码 | `nf4_gpu`（`bs=1`） | **`11.72s`**（`0.31s`/条） | `4778.4 MB` | `5708.4 MB` |
| 7 套骨架关节语义编码（281 关节 / 187 唯一） | `nf4_gpu`（`bs=1`） | **`14.28s`** | `4778.4 MB` | `5708.4 MB` |
| `bf16_cpu` 非量化样本核验 | CPU `bf16`（3 文本） | 加载 `27.28s` + 编码 **`216.18s`** | `0 MB` | **`10472.0 MB`** |
| TopX 60 帧推理（X-Bot 52，`cfg=2.0`） | `topx` env，50 步 | `~21.4s`/条 | **`646.0 MB`** | — |
| TopX 60 帧推理（Sheep 24 / Bird 55） | `topx` env，50 步 | `~8.6s` / `~23.0s` | `~640–646 MB` | — |
| Box2TopX 复测（360 组） | `T3` `11.2/22.3s`；`T4` `2.6/5.4s` | 总计 `50m08s` | `~646 MB` | — |
