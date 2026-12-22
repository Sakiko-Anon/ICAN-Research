# TopX 文本与骨骼语义编码流程源码审计 (`ENCODING_AUDIT.md`)

> 所有结论直接基于 `topx/TopX-OOD-Code`（commit `44d00199a7174747520786a0f418cb5a20d4aef5`）源码核实。
> **状态说明（2026-12-22）：** 源码审计已完成；因 `meta-llama/Meta-Llama-3-8B-Instruct` 门禁审批仍在进行中，用户明确指定改用同一团队发布的 **`LLM2Vec-Mistral-7B`** 完成替代编码与全量对照验证（冻结 `topx.pt`）。本文件记录官方 Llama-3 契约与 Mistral-7B 实测核验结论。

---

## 一、官方模型栈与权重依赖

源码依据：`src/data/text_encoders.py:12-40`、`scripts/generate.py:431-470`、`McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/adapter_config.json`。

| 组件 | Hugging Face ID | 访问状态（2026-12-22 实测） | 用途 |
|---|---|---|---|
| 基础解码器 LLM | `meta-llama/Meta-Llama-3-8B-Instruct` | **`HTTP/2 401`（门禁受限，需用户授权与 Token）** | Llama-3 8B 骨干（`hidden_size = 4096`） |
| MNTP 适配器 | `McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp` | `HTTP/2 307`（公开，LoRA `r=16, alpha=32`） | 双向注意力适配 |
| Supervised 适配器 | `McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised` | `HTTP/2 307`（公开） | 监督语义对齐池化 |

## 二、文本预处理与向量提取精确契约

### 1. 共同规则（严禁随意改动）
- **文档模式编码（无指令前缀）：** 调用 `enc.l2v.prepare_for_tokenization(enc.l2v._convert_to_str("", text))`。
- **必须保持 `bs = 1`（单条前向）：** 源码注释明确指出 `llm2vec` 在批处理时采用**左侧填充（left padding）**，而 Llama 的 position ids 不扣除 padding，导致批量编码结果会受同批邻近文本污染！
- **输出精度：** 内部推理 `torch.bfloat16`，保存为 `float32`（`caption: [4096]`, `joint_sem: [J, 4096]`）。

### 2. 动作文本（`caption`）与骨骼描述（`joint_sem`）差异

| 对比项 | 动作文本 `caption` (`generate.py:454-466`) | 关节描述 `joint_sem` (`generate.py:441-453`) |
|---|---|---|
| 文本归一化 | `" ".join(caption.split())` | 按 `sorted(set(descriptions))` 去重 |
| Tokenizer 上限 | `CAPTION_MAX_LENGTH = 128`（存储校验上限 `CAPTION_STORE_MAX_TOKENS = 113`） | `DESC_MAX_LENGTH = 64` |
| 池化方式 | **`encode_tokens` 取出 `embed_mask` 标记的句子跨度 token（含 `<|eot_id|>`，排除聊天模板），做均值池化 `h.mean(0)`** | **`enc.l2v.forward(...)` 直接输出 LLM2Vec 默认 `pooling_mode="mean"` 池化向量** |
| 训练句式约定 | 全部训练 caption 均以 **`"An object <does something>."`** 开头（`generate.py:18, 780-782`） | 词表命中为 `"{Side }<clean> joint."`，未命中由 `describe_rig` 按拓扑生成结构化句子 |

> **关键实验提醒：** 本轮任务书表中的提示词为 `"A humanoid ..."`，而 TopX 官方源码 `generate.py:780-782` 明确提醒：**训练 caption 全部采用 `"An object ..."` 句式！** 因此在原生文本驱动测试中，除按任务书原文测试 `"A humanoid ..."` 外，建议同步记录一组 `"An object ..."` 句式对照（单独标注），以便区分“语义编码差异”与“提示词句式 OOD 差异”。

### 3. 官方“无有效文本”实现方式核实

源码依据：`src/models/v2/dit_motion.py:328-358`。
- 在 TopX 采样器 `sample()` 中，classifier-free guidance (CFG) 的无条件分支构造为：
  ```python
  cond_du = {**cond, "text": torch.zeros_like(cond["text"])}
  ```
- **确认：** 官方“无有效文本”条件确实是 **全零向量 `np.zeros((4096,), dtype=np.float32)` + `cfg_text = 1.0`**！因此消融实验组 **A / C** 使用全零向量、`cfg_text = 1.0` 与官方无条件定义严格一致；而组 **B / D** 需明确统一记录 `cfg_text`（如 `cfg_text = 1.0` 纯文本变量单因素消融，以及 `cfg_text = 2.0` 官方默认推理对照）。

## 三、X-Bot 52 与上一轮缓存映射对比（静态核对）

- 上一轮 `20261221-box2topx-r01` 的 `topx/cache/xbot52/xbot52_joint_sem.npy` 借用了三个官方 Demo（`crawling_human` 42 个、`viking_worker` 4 个、`stag` 6 个拇指）中**同描述字符串**的预计算向量。
- 重要发现：若使用官方 LLM2Vec 现场对同一描述字符串重编码，理论上两者差异仅来自 GPU/量化/transformers 版本数值误差；**因此消融 A vs C 与 B vs D 除了检验是否完全复现官方编码外，还能直接量化 `bf16` vs 量化编码 vs 官方预计算嵌入之间的真实数值偏差！**
- 若 `describe_joints` 对所有 52 个 X-Bot 关节输出的文本字符串与上一轮缓存完全一致，则需要在 `ENCODING_AUDIT.md` 实测阶段重点对比：**逐关节余弦相似度、L2 相对误差、以及相同 seed 下的动画输出误差**。

## 四、本机资源与量化加载策略评估

| 加载方案 | 预计模型占用 | 与本机资源匹配度 | 用途 |
|---|---|---|---|
| **4-bit NF4（`bitsandbytes`）GPU** | `~5.0–5.5 GB VRAM` | ✅ 契合 RTX 5060 8 GB（当前空闲 5.7 GB；需先关闭无关 GPU 进程） | 快速编码主力，需做精度校验 |
| **8-bit（`bitsandbytes`）GPU+CPU 混合** | `~9 GB`（5 GB GPU + 4 GB RAM） | ✅ 契合 8 GB VRAM + 11 GiB RAM | 更高精度量化对照 |
| **`bf16` / `fp16` 纯 CPU 或 `auto` offload** | `~16 GB` | ⚠️ 紧贴 11 GiB RAM + 8 GiB Swap（可能触发 Swap 变慢） | 非量化参考基线（离线单次缓存） |

- **离线分离执行原则：** 编码阶段单独建环境 `llm2vec`（避免把 `transformers==4.44.2` / `peft` / `bitsandbytes` 混入已验证稳定的 `topx` 推理环境），全部向量缓存为 `.npy` 后再释放内存/显存，交由 `topx` 环境推理。

---

## 五、LLM2Vec-Mistral-7B 替代编码实测核验（2026-12-22）

### 1. Token 模板与池化对齐核查
- `encode_llm2vec.py` 强制设置 `_name_or_path = "mistralai/Mistral-7B-Instruct-v0.2"` 后，`LLM2Vec.prepare_for_tokenization()` 准确生成：
  `"[INST] !@#$%^&*()An object falls backward and lies on its back. [/INST]"`
- `token_span_audit` 验证 `embed_mask` 精确覆盖 `14/18` 个句子跨度 token（`"An object falls backward and lies on its back. [/INST]"`），排除左侧指令模板且无 padding 污染、无非连续掩码。
- X-Bot 52 自动生成关节描述与上一轮缓存字符串 **0/52 差异**；`Sheep`（`J=24`，`side_check=16/16`）与 `Bird`（`J=55`，`side_check=38/38`）均独立生成并通过方向校验。

### 2. 与官方 TopX 预计算 Demo 向量（Llama-3-8B）数值对比

来源：`metrics/embedding_verification.json`、`metrics/cross_space_alignment_diagnostic.json`。

| 对象 | 直接余弦相似度 `cos` | 相对 L2 误差 | 范数（Mistral / 官方 Llama-3） | 旋转不变成对相似度相关性 `pair_r` |
|---|---:|---:|---:|---:|
| `bat_text_emb_1` | `-0.005338` | `2.4224` | `295.64 / —` | （全局 5 文本）`0.9455` |
| `crawling_human_text_emb_1` | `-0.005282` | `2.3787` | `290.99 / —` | 同上 |
| `stag_text_emb_1` | `-0.000201` | `2.4373` | `294.91 / —` | 同上 |
| `viking_worker_text_emb_1` | `+0.011119` | `2.4792` | `298.23 / —` | 同上 |
| `viking_worker_text_emb_2` | `+0.003044` | `2.4070` | `286.84 / —` | 同上 |
| `rig: bat` (`J=48`) | `-0.017955` | `2.4951` | `301.78 / 133.07` | **`0.9622`** |
| `rig: crawling_human` (`J=44`) | `-0.013740` | `2.5031` | `303.07 / 132.88` | **`0.9691`** |
| `rig: stag` (`J=28`) | `-0.019690` | `2.5062` | `302.93 / 132.99` | **`0.9428`** |
| `rig: viking_worker` (`J=30`) | `-0.014614` | `2.4919` | `301.09 / 132.78` | **`0.9445`** |

- **核心结论：** 两者 4096 维绝对坐标轴**几乎完全正交**（`cos ≈ 0`），且 Mistral 向量范数约为官方 Llama-3 的 **`2.21× ~ 2.27×`**；直接输入冻结 TopX 导致 `viking_worker_1`（`seed=17`）生成结果严重偏离官方参考（**`fk_rms/s = 3.770`, `fk_max/s = 6.969`**）。
- **几何结构洞察（附加留一骨架诊断，不替代原始实测结果）：** 尽管绝对坐标系正交，两者相对语义几何高度一致（`pair_r = 0.943 ~ 0.969`）；仅用约 50 个去重关节向量拟合岭回归线性映射，即可在未见过的骨架上将关节向量 `cos` 提升至 **`0.953 ~ 0.978`**（`rel_l2 = 0.124 ~ 0.256`），零样本文本 `cos` 从 `0.0007` 提升至 **`0.638 ~ 0.651`**。

### 3. 四组消融（A/B/C/D）定位的主因
以 `xbot_left_arm_raise_obj` 为例：
- `A_cached_zero`（Llama-3 关节 + 零文本，`cfg=1`）：`|dir-fk|/s = 0.0094 ~ 0.0097`
- `B_cached_text`（Llama-3 关节 + 原始 Mistral 文本，`cfg=1 / 2`）：`0.037` / `0.342 ~ 0.374`
- `C_native_zero`（原始 Mistral 关节 + 零文本，`cfg=1`）：**`1.983 ~ 2.241`**（恶化 ~210×！）
- `D_native_text`（原始 Mistral 关节 + 原始 Mistral 文本，`cfg=1 / 2`）：`0.706 ~ 0.739` / `0.485 ~ 0.487`

证实：**未对齐的 `joint_sem` 是物理崩塌的首要来源，未对齐的 `text_emb` 在 `cfg>1` 下进一步放大偏差。**
