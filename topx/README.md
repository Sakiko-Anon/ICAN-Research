# TopX 本地部署目录 (`topx/`)

- **源码：** `TopX-OOD-Code/`（https://github.com/CHDTevior/TopX-OOD-Code，commit `44d00199a7174747520786a0f418cb5a20d4aef5`，MIT License）
- **权重（本地隔离，不入库）：**
  - `models/topx.pt`（https://huggingface.co/Tevior/TopX-OOD ，CC BY-NC 4.0）
  - `models/Meta-Llama-3-8B-Instruct/`（官方 TopX LLM2Vec 基座，经 HF 授权下载校验）
  - `models/Mistral-7B-Instruct-v0.2/`（替代编码对比实验基座）
- **缓存（本地隔离，不入库）：** `cache/xbot52/`
  - `xbot52_rig.npz`：X-Bot 52 骨架 TopX 规范定义（`+Y up, +Z forward, +X left`，保留原始 T-pose Rest Pose）
  - `xbot52_joint_sem.npy`：52/52 解剖对应的官方预计算 LLM2Vec 关节语义向量（后续实验已支持官方 Llama-3-8B 独立复现）
  - `xbot52_joint_sem_sources.json`：每个关节语义向量的来源审计
  - `zero_text_emb.npy`：无文本提示条件下的全零向量（`cfg_text=1.0`）
- **独立环境：** Conda `topx`（Python 3.10.22，`torch==2.8.0+cu128`）与 `llm2vec`（文本/骨骼语义编码；未修改现有 `unimate` / `s1bbox` / `s2motion`）
- **一键运行官方 Demo：** `bash topx/scripts/run_demos.sh`

## 关联实验报告（全部见 [实验总索引](../experiments/README.md)）

| 实验 ID | 主题 | 报告 |
| --- | --- | --- |
| `20261221-box2topx-r01` | TopX 本地部署、`KTJD-17` 接口审计与 Box2TopX 替换验证（60/120/180/240 帧） | [REPORT_zh.md](../experiments/Box2TopX/20261221-box2topx-r01/REPORT_zh.md) |
| `20261222-topx-semantic-encoding-r01` | `LLM2Vec-Mistral-7B` 替代编码负结果验证 | [REPORT_zh.md](../experiments/Box2TopX/20261222-topx-semantic-encoding-r01/REPORT_zh.md) |
| `20261222-topx-semantic-encoding-llama3-r01` | 官方 `LLM2Vec-Meta-Llama-3-8B-Instruct` 完整复现与非人形扩展 | [REPORT_zh.md](../experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/REPORT_zh.md) |
| `20261222-topx-position-rotation-control-r01` | `KTJD-17` 位置与旋转解耦控制独立验证（`C0–C6`、`S09/S10` 轴向扭转、DancingBox 实拍与 UniMate 对照） | [REPORT_zh.md](../experiments/Box2TopX/20261222-topx-position-rotation-control-r01/REPORT_zh.md) |
