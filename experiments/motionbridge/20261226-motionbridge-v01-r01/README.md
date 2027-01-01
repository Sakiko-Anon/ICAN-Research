# MotionBridge v0.1 工程抽取与端到端回归验收（`20261226-motionbridge-v01-r01`）

- **实验 ID**：`20261226-motionbridge-v01-r01`
- **模块**：`motionbridge`（公共运动中间层）
- **日期**：2026-12-26
- **代码基线**：`4d204fb815d6eca8e8b9e8f35277862f841b0e42`
- **工程验收状态**：**PASS**（CPU 契约与确定性回归 20/20 全通过；Deterministic / UniMate / TopX 同源 60 帧冒烟全通过；Blender 4.5.10 LTS `.blend/.glb/.fbx` 导出与回读 3/3 全通过）

## 概览

本轮将散落于 6 组历史实验中的 DancingBox 分段 BBox 读取、坐标与时间轴处理、骨架映射、最小弧 Swing / FK / IK / 零泄露 SLERP & PCHIP、UniMate (HML-12) 与 TopX (KTJD-17) 适配器及 Blender 导出逻辑抽取为独立、可测试、可追溯的 Python 包 [`motionbridge/`](../../../motionbridge/)。

- **完整中文验收报告**：[REPORT_zh.md](REPORT_zh.md)
- **任务书与资产清单**：[TASK.md](TASK.md) · [inputs/INVENTORY.json](inputs/INVENTORY.json)
- **失败分析与工程边界**：[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)
- **一键复现命令**：[COMMANDS.md](COMMANDS.md)
- **模块文档**：[docs/motionbridge/README.md](../../../docs/motionbridge/README.md) · [DATA_CONTRACT.md](../../../docs/motionbridge/DATA_CONTRACT.md) · [ADAPTER_CONTRACT.md](../../../docs/motionbridge/ADAPTER_CONTRACT.md) · [MIGRATION.md](../../../docs/motionbridge/MIGRATION.md)

## 三后端同源条件关键帧预览（`standing-lifting_arm` win60, `S=32..91`, 30 FPS）

![three_backends_keyframes](previews/three_backends_keyframes.png)

> 所有三条路线共用同一份 `MotionObservation`（SHA256 `29fc6ac5...`）、同一份 `MotionCondition`（SHA256 `82e0adf5...`）与同一份 `MotionInitialPose`（SHA256 `789aa488...`）。大体积二进制产物（`.npz`/`.blend`/`.glb`/`.fbx`）保留在本地受控工作区，已通过 `manifest.json` 记录校验与索引。
