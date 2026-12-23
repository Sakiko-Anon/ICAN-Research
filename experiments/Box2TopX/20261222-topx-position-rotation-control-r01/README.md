# `20261222-topx-position-rotation-control-r01`

**TopX (`KTJD-17`) 位置与旋转控制接口独立验证**（X-Bot 52 关节，30 FPS / 60 帧，复用已复现的官方 `LLM2Vec-Meta-Llama-3-8B-Instruct` `nf4_gpu` 语义向量）。

- **实验状态**：✅ **已完成**（含零泄露单元测试、骨盆基向量缺陷修复与重跑、Stage 3/4 `S01–S10` + `N01/03/04` dev + `N07–N12` 留出 test、Stage 5 `Simple_Test` 6 段实拍链路、Stage 4 `UniMate U1` 对照、6 张图表、10 段对比视频、10 张关键帧图、14 套 Blender 资产导出）。
- **规模**：`284` 个文件 / `225.34 MB`（`EXPERIMENT_MATRIX.csv` 共 `216` 行组合）。

## 快速入口

- 📄 **[REPORT_zh.md](REPORT_zh.md)**：通俗易懂的完整中文实验总结（直答全部 8 个核心问题）
- 🔍 **[INTERFACE_AUDIT.md](INTERFACE_AUDIT.md)**：`KTJD-17` 通道职责、Direct–FK 解耦与 UniMate `HML-12` 接口核查
- 🧪 **[METHOD.md](METHOD.md)** / **[PREREGISTERED_CRITERIA.md](PREREGISTERED_CRITERIA.md)**：零泄露条件构造、冻结超参与预注册评价规则
- ⚠️ **[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)**：已修复缺陷（骨盆向量）与全部模型/表示级失败案例
- 🔁 **[COMMANDS.md](COMMANDS.md)** / **[scripts/run_all.sh](scripts/run_all.sh)**：一键复现命令
- 📊 **`comparisons/plots/`**：6 张分析对比图
- 🎬 **`comparisons/videos/`** & **`comparisons/contact_sheets/`**：10 段同步对比视频与关键帧图
- 🧊 **`animations/blender/`**：14 套可编辑 `.blend / .glb / .fbx`（回读误差 `1e-6`）

## 目录结构

```text
20261222-topx-position-rotation-control-r01/
├── TASK.md / README.md / REPORT_zh.md
├── INTERFACE_AUDIT.md / METHOD.md / PREREGISTERED_CRITERIA.md
├── FAILURE_ANALYSIS.md / COMMANDS.md
├── EXPERIMENT_MATRIX.csv / ARTIFACT_MANIFEST.csv / manifest.json
├── embeddings/      # 新增编码的 9 条 Llama-3 caption 向量 (N01-N06, S08-S10)
├── inputs/          # synthetic (S01-S10), d3 (N01-N12), dancingbox (6 实拍)
├── scripts/         # 控制库、实验脚本、绘图、视频渲染、Blender 导出与一键脚本
├── runs/            # 各阶段矩阵与运行记录
├── metrics/         # 逐动作/汇总 CSV & JSON 与 Blender 回读审计
├── animations/      # NPZ 与 14 套可编辑 Blender (.blend/.glb/.fbx)
└── comparisons/     # plots/ (6), videos/ (10), contact_sheets/ (10)
```

> 说明：本目录不上传大模型权重与大型二进制缓存至 GitHub；大体积 `.blend/.glb/.fbx/.mp4/.npz` 已归档至团队飞书云盘：[20261222-topx-position-rotation-control-r01](https://gcntfe9jqoe9.feishu.cn/drive/folder/RthufY96ClRN3EdGvrecPKFQn1E)（19 个文件，`106.03 MB`，上传记录见 [feishu_drive_upload.json](metrics/feishu_drive_upload.json)）。未覆盖任何历史实验目录。
