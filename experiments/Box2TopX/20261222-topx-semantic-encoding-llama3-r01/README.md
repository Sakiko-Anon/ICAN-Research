# `20261222-topx-semantic-encoding-llama3-r01` — TopX 官方原版 `LLM2Vec-Meta-Llama-3-8B-Instruct` 语义编码完整复现

- **状态：** 运行完成（**官方向量近乎逐位复现**：`bf16_cpu` `cos = 0.999955 ~ 0.999965`；`nf4_gpu` `cos = 0.982 ~ 0.985`、`pair_r = 0.986 ~ 0.997`、`viking_worker_1` `fk_rms/s = 0.05653`）
- **日期：** 2026-12-22
- **核心报告：** [REPORT_zh.md](REPORT_zh.md)
- **前序对照：** [20261222-topx-semantic-encoding-r01（Mistral-7B 替代实验）](../20261222-topx-semantic-encoding-r01/README.md) · [20261221-box2topx-r01](../20261221-box2topx-r01/README.md)

## 文档索引

- [TASK.md](TASK.md) · [REPORT_zh.md](REPORT_zh.md) · [ENCODING_AUDIT.md](ENCODING_AUDIT.md) · [ENVIRONMENT.md](ENVIRONMENT.md) · [COMMANDS.md](COMMANDS.md) · [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) · [ARTIFACT_MANIFEST.csv](ARTIFACT_MANIFEST.csv) · [manifest.json](manifest.json)
