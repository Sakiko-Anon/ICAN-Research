# `20261222-topx-semantic-encoding-r01` — TopX 文本及骨骼语义编码完整复现（`LLM2Vec-Mistral-7B` 替代验证）

- **状态：** 运行完成（主实验结论为诚实负结果：原始未对齐 `LLM2Vec-Mistral-7B` 无法直接替代冻结 TopX 的 `Llama-3-8B` 编码器；已定位原因并验证 `pair_r = 0.943 ~ 0.969` 可线性对齐子空间）
- **日期：** 2026-12-22
- **核心报告：** [REPORT_zh.md](REPORT_zh.md)
- **前序实验：** [20261221-box2topx-r01](../20261221-box2topx-r01/README.md)（保留未改动）

## 核心文档索引

- [TASK.md](TASK.md) — 实验任务书与方案变更记录
- [REPORT_zh.md](REPORT_zh.md) — 通俗中文总结报告（逐条回答 8 个核心问题）
- [ENCODING_AUDIT.md](ENCODING_AUDIT.md) — TopX 官方编码契约与 Mistral-7B 实测核验
- [ENVIRONMENT.md](ENVIRONMENT.md) — 隔离环境、权重 SHA256、资源与耗时实测
- [COMMANDS.md](COMMANDS.md) — 完整可复现命令
- [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) — 失败案例、工程修复与指标边界
- [ARTIFACT_MANIFEST.csv](ARTIFACT_MANIFEST.csv) / [manifest.json](manifest.json) — 完整产物清单

## 目录结构

```text
20261222-topx-semantic-encoding-r01/
├── scripts/        # LoRA 合并、LLM2Vec 编码、核验、消融、复测、绘图、视频、Blender 导出
├── embeddings/     # nf4_gpu 与 bf16_cpu 离线缓存向量 + 骨架 rigs（已 .gitignore 大二进制）
├── runs/           # native_text / semantic_ablation / box2topx_semantic_retest / nonhumanoid
├── metrics/        # 全部 JSON 评价结果与核验汇总
├── animations/     # 12 组可编辑 Blender 工程（.blend / .glb / .fbx）
├── comparisons/
│   ├── plots/      # 4 张核心对比图 PNG
│   ├── videos/     # 6 段同步对比视频 MP4
│   └── contact_sheets/ # 6 张关键帧联系表 JPG
└── logs/           # pip_freeze_llm2vec.txt
```
