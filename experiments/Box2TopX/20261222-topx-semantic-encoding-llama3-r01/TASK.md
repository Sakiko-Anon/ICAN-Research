# 实验任务书登记：`20261222-topx-semantic-encoding-llama3-r01`

- **实验编号：** `20261222-topx-semantic-encoding-llama3-r01`
- **工作区：** `D:\Projects\SSH\ican`
- **执行环境：** RTX 5060 Laptop 8 GB、WSL2 `Ubuntu-22.04`（`11 GiB` RAM + `8 GiB` Swap）
- **前序对照实验：**
  - `experiments/Box2TopX/20261221-box2topx-r01/`（缓存映射 + 零文本基线）
  - `experiments/Box2TopX/20261222-topx-semantic-encoding-r01/`（`LLM2Vec-Mistral-7B` 跨编码器替代验证，保留未改动）
- **本轮目标：** 在 `meta-llama/Meta-Llama-3-8B-Instruct` 门禁审批通过（`HTTP 200` 验证）后，使用**官方同源 `LLM2Vec-Meta-Llama-3-8B-Instruct` 编码栈**完整替换上一轮的 `LLM2Vec-Mistral-7B` 替代方案，**冻结 `topx.pt`（不重新训练）**，重新完成：
  1. 权重下载（SHA256 逐位核对官方 HF LFS）、低内存分片合并与 `nf4_gpu` + `bf16_cpu` 参考编码；
  2. 官方 Demo 预计算向量逐项数值核验与同种子 `viking_worker_1` 动画对比；
  3. X-Bot 52 原生文本驱动测试（38 组，含 6 基础动作、左右互换、快慢速度与 `"An object"` / `"A humanoid"` 句式对照）；
  4. A/B/C/D 四组语义消融（48 组，缓存映射 vs 原生 Llama-3 编码 × 零文本 vs 完整文本）；
  5. Box2TopX 运动补全复测（360 组：`Simple_Test` 6 段 + `D3_test` 6 段 × `K3_9 / G2_20 / G3_30` × `B1_SLERP / B2_PCHIP / T3 / T4+R5` × `no_sem / full_sem`）；
  6. 非人形骨架扩展测试（`Sheep` `J=24` 与用户确认替代 `Chicken` 的 `Bird` `J=55`，共 16 组）。
