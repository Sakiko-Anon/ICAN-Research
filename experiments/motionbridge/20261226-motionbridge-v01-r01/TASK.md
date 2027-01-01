# 任务说明与 M0 资产审计（`20261226-motionbridge-v01-r01`）

## 1. 任务目标

依据任务书 `MotionBridge_v0.1_TASK_20261226.md`，构建独立、可复用的公共运动中间层 `motionbridge`，使同一份标准化代理观测经过同一套配置映射与运动学解算，输出与生成模型无关的 `MotionCondition` 与零泄露 `MotionInitialPose`，并分别交给 `DeterministicBackend`、`UniMateAdapter`（HML-12）与 `TopXAdapter`（KTJD-17）生成可编辑三维骨骼动画。

## 2. 冻结验收阈值（M0 冻结）

| 验收维度 | 冻结阈值 | 说明 |
|---|---|---|
| CPU 单元测试 | 20/20 PASS | 涵盖 schema roundtrip、无 pickle、坐标/时间轴、无硬编码索引（随机重排+重命名 `<1e-12 BU`）、第二套非人形合成双翼 rig（非 BFS + 非单位 `rest_local_rotations`）、固定骨长、遮挡隔离、轴向扭转不可辨识、零隐藏帧泄露、映射错误诊断、MAV2 CPU 冒烟及双适配器干跑 |
| 历史确定性回归（3 段真实 Simple_Test × M5/M6/M7） | FK RMS `<= 1e-5 BU`；旋转测地误差 `<= 1e-3°`；骨长误差 `<= 1e-6 BU` | 历史文件均为 `float64`；以 `local_quat_slerp` 兼容模式做代码回归（不宣称独立真实 MoCap 准确率） |
| 3 后端同源 GPU 冒烟（`standing-lifting_arm` win60） | 同一 `condition_sha256`；输出有限；骨长 `<= 1e-6 BU`；`kept_norm_max_err < 1e-4`；完整报告 FK/方向/非目标漂移与 Direct–FK 差 | Deterministic + UniMate (`t_start=0.75`, `seed=42`) + TopX (`t_start=0.75 -> 0.76`, `seed=42`) |
| 动画导出与回读 | `fk_to_blender_max_err < 0.005 m`；`glb_roundtrip_max_pos_err < 0.005 m`；GLB/FBX 层级 52/52 匹配 | Windows Blender 4.5.10 LTS 实测，同时产出 `.blend` / `.glb` / `.fbx` 与关键帧预览 |

## 3. M0 环境与资产盘点结果

- **Git 基线**：`4d204fb815d6eca8e8b9e8f35277862f841b0e42`（保留工作区已有他人未提交改动，本轮仅新增独立目录）。
- **本机环境**：
  - Windows Python `3.11.9`（`numpy 2.4.2`, `scipy 1.17.1`, `pytest 9.1.1`, `PyYAML`, `Pillow`）
  - Windows Blender `4.5.10 LTS`（`C:\Program Files\Blender Foundation\Blender 4.5\blender.exe`）
  - WSL2 `Ubuntu-22.04`，GPU：`NVIDIA GeForce RTX 5060 Laptop GPU`（8151 MiB）
  - WSL2 Conda 环境：`unimate`（含 UniMate + PyTorch CUDA）、`topx`（含 TopX + PyTorch CUDA，无 PyYAML）、`llm2vec`、`mocapanything_v2`、`s1bbox`、`s2motion`
  - WSL2 Blender `4.0.2`（`/home/felix/bin/blender`）
- **核心权重与缓存核验**：全部存在，无缺失阻塞项（详细路径、字节数与 SHA256 见 [inputs/INVENTORY.json](inputs/INVENTORY.json)）。
