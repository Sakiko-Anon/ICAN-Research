# 实验任务书登记：`20261222-topx-semantic-encoding-r01`

- **实验编号：** `20261222-topx-semantic-encoding-r01`
- **工作区：** `D:\Projects\SSH\ican`
- **执行环境：** RTX 5060 Laptop 8 GB（当前空闲 ~5.7 GB）、WSL2 `Ubuntu-22.04`（当前 RAM 11 GiB + Swap 8 GiB，磁盘 `/` 871 GiB 可用、`D:\` 234 GiB 可用）
- **前序实验：** `experiments/Box2TopX/20261221-box2topx-r01/`
- **目标：** 完整复现 TopX 官方 LLM2Vec（`Meta-Llama-3-8B-Instruct` + MNTP + supervised）文本与骨骼语义编码流程，验证与官方预计算向量的一致性，完成：
  1. LLM2Vec 本地部署（支持 `bf16` CPU / 混合 offload / 4-bit / 8-bit 量化与离线缓存）；
  2. 官方 Demo 文本与关节语义重编码数值核验与同种子动画对比；
  3. X-Bot 52 完整原生文本驱动生成测试（含 6 基础动作 + 左右互换 + 快慢速度对照）；
  4. A/B/C/D 四组语义信息消融（缓存映射 vs 官方编码 × 无有效文本 vs 完整文本）；
  5. Box2TopX 运动补全复测（`Simple_Test`、`D3_test`、`K3_9`、`G2_20`、`G3_30`）；
  6. 非人形骨架扩展测试（`Sheep`、`Chicken` 或用户确认的替代鸟类骨架 `Bird Rig/bird.glb`）。

## 方案变更与已确认决策（2026-12-22）

- **替代编码模型（用户明确指令）：**
  - 因 `meta-llama/Meta-Llama-3-8B-Instruct` 门禁访问申请仍在等待审批，本轮改用同一研究团队发布的 **`LLM2Vec-Mistral-7B`** 验证其对 TopX 文本及骨骼语义编码的替代可行性，**冻结 TopX 主模型权重（不重新训练）**：
    - Base：`mistralai/Mistral-7B-Instruct-v0.2`（`gated=False`，`14.48 GB` safetensors；从 ModelScope 官方镜像 `LLM-Research/Mistral-7B-Instruct-v0.2` 下载，3 个分片 SHA256 与官方 Hugging Face LFS 逐位一致）
    - MNTP：`McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp`（`83.9 MB`，已下载）
    - Supervised：`McGill-NLP/LLM2Vec-Mistral-7B-Instruct-v2-mntp-supervised`（`83.9 MB`，已下载）
  - **关键科学前提：** 尽管 Mistral-7B 与 Llama-3-8B 隐层维度均为 4096，但两者向量空间未对齐；冻结的 TopX `text_mlp` / `joint_sem` 线性层是在 Llama-3-8B LLM2Vec 空间上训练的，因此本轮以实证检验跨编码器替代是否可用、如实记录全部正/负结果。
- **量化对照策略（用户确认 A2）：** 主实验使用 `4-bit NF4` GPU 离线缓存（`nf4_gpu`），并对代表性样本额外执行 `bf16_cpu` 非量化参考编码以量化误差。
- **非人形替代骨架（用户确认 A3）：** 工作区无 `Chicken` 模型，采用 `provided_models/Bird Rig/bird.glb`（`J=55`，`avian`）替代，搭配 `SheepChain/Sheep.glb`（`J=24`，`quadrupedal`）。
