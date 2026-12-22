# 原版 `LLM2Vec-Meta-Llama-3-8B-Instruct` 编码核验报告 (`ENCODING_AUDIT.md`)

> 实验编号：`20261222-topx-semantic-encoding-llama3-r01` ｜ 日期：2026-12-22

## 一、Token 模板与池化契约核查

`encode_llm2vec.py --backbone llama3` 强制保持 `_name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"`，严格复现 TopX `src/data/text_encoders.py:12-120` 与 `scripts/generate.py:431-470`：
- `bs = 1` 单条前向，排除左侧 padding 对 Llama position ids 的污染。
- `token_span_audit` 实测输出：
  - `wrapped`: `"<|start_header_id|>user<|end_header_id|>\n\n!@#$%^&*()An object falls backward and lies on its back.<|eot_id|>"`
  - `decoded_embed_span`: `"An object falls backward and lies on its back.<|eot_id|>"`（`11/16` token，严格匹配 `doc_ids + [eot]` 前缀与连续性断言）。
- X-Bot 52 关节描述与上一轮缓存 **0/52 差异**；`Sheep`（`J=24`, `16/16`）与 `Bird`（`J=55`, `38/38`）独立生成并通过方向校验。

## 二、与官方 TopX 预计算 Demo 向量数值对比

来源：`metrics/embedding_verification.json`。

| 对象 | `nf4_gpu` vs 官方 `cos` | `bf16_cpu` vs 官方 `cos` | `nf4_gpu` `rel_l2` | `bf16_cpu` `rel_l2` | 范数（`nf4` / `bf16` / 官方） | `pair_r`（`nf4` vs 官方） |
|---|---:|---:|---:|---:|---:|---:|
| `bat_text_emb_1` | `0.984888` | — | `0.1738` | — | `— / — / 134.31` | （全局 5 文本）**`0.99684`** |
| `crawling_human_text_emb_1` | **`0.984635`** | **`0.999955`** | `0.1747` | **`0.00953`** | `133.84 / 135.26 / 135.15` | 同上 |
| `stag_text_emb_1` | `0.985170` | — | `0.1727` | — | `— / — / 132.70` | 同上 |
| `viking_worker_text_emb_1` | **`0.985420`** | **`0.999965`** | `0.1705` | **`0.00847`** | `130.33 / 130.69 / 130.82` | 同上 |
| `viking_worker_text_emb_2` | `0.984811` | — | `0.1737` | — | `— / — / 130.83` | 同上 |
| `rig: bat`（48 关节） | **`0.982056`** | — | `0.1884` | — | `132.77 / — / 133.07` | **`0.98552`** |
| `rig: crawling_human`（44 关节） | **`0.983809`** | — | `0.1800` | — | `133.08 / — / 132.88` | **`0.99644`** |
| `rig: stag`（28 关节） | **`0.984439`** | — | `0.1762` | — | `132.82 / — / 132.99` | **`0.98918`** |
| `rig: viking_worker`（30 关节） | **`0.984225`** | — | `0.1774` | — | `132.60 / — / 132.78` | **`0.99395`** |

## 三、量化误差与同种子动画验证

- **`nf4_gpu` vs `bf16_cpu`（3 条文本）：** `cos = 0.9847 ~ 0.9855`, `rel_l2 = 0.170 ~ 0.175`, 范数差异 `<1.1%`；而 **`bf16_cpu` vs 官方预计算高达 `cos = 0.999955 ~ 0.999965`（`rel_l2 = 0.0085 ~ 0.0095`）**，证明编码管线与官方实现几乎**逐位等价**！
- **`viking_worker_1`（`seed=17`）同种子动画对比（`nf4_gpu` vs 官方）：** **`fk_rms/s = 0.05653`, `fk_max/s = 0.08006`**（对比此前 Mistral-7B 替代方案的 `3.76993 / 6.96930`，误差收敛 **67 倍**）。
