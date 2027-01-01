# MotionBridge v0.1 — 公共运动中间层

MotionBridge 是 ICAN 项目的公共运动数据与运动学中间层。它将来自外部实体骨骼代理（DancingBox 分段 BBox、稀疏关键帧姿态或 MoCapAnything V2）的观测结果标准化为与目标骨架和生成模型无关的数据契约，经显式配置映射与通用运动学解算形成统一的 `MotionCondition` 与零泄露初值 `MotionInitialPose`，再交给任意可替换后端（确定性 IK/SLERP/PCHIP、UniMate、TopX）输出可编辑三维骨骼动画。

整个正常运行链路**不调用 Agent 或在线 LLM 做逐帧判断**，核心包仅依赖 Python 3.10+、NumPy 和 SciPy（YAML 仅在读取 `.yaml` 配置时延迟加载）。

## 总体数据流

```mermaid
flowchart TD
    A["MoCap 产物 / 稀疏姿态输入<br/>(DancingBox split-BBox / JSON / MAV2 NPZ)"] --> B["MotionObservation<br/>(源代理观测, 独立于目标骨架)"]
    B --> C["ProxySpec + SkeletonSpec + MappingSpec<br/>(ConfiguredMapper 校验边拓扑, 无硬编码索引)"]
    C --> D["MotionCondition<br/>(目标骨架结构化条件, 区分观测/推导/假设/未知)"]
    D --> E["MotionInitialPose<br/>(零泄露 IK / SLERP / PCHIP 初值)"]
    D --> F1["DeterministicBackend<br/>(CPU, 无权重)"]
    E --> F1
    D --> F2["UniMateAdapter<br/>(HML-12, 子槽位旋转 + ICPlan 部分加噪)"]
    E --> F2
    D --> F3["TopXAdapter<br/>(KTJD-17, 位置/旋转解耦 + Llama-3 语义 + T4)"]
    E --> F3
    F1 --> G["MotionResult<br/>(真实 FK 姿态 + 可选 Direct 位置 + 审计元数据)"]
    F2 --> G
    F3 --> G
    G --> H["导出桥接<br/>(motion.npz + Blender .blend / .glb / .fbx + 回读审计)"]
```

## 目录布局

| 路径 | 职责 |
|---|---|
| `motionbridge/schema/` | 六类核心数据契约（`SkeletonSpec`/`ProxySpec`、`MotionObservation`、`MappingSpec`、`MotionCondition`、`MotionResult`）与初值对象（`MotionInitialPose`）及严格校验器 |
| `motionbridge/io/` | 无 pickle 目录包序列化（`metadata.json` + `arrays.npz`）、DancingBox 分段 BBox 读取器、稀疏/MAV2 姿态读取器、rig/配置加载器 |
| `motionbridge/geometry/` | 坐标系变换、四元数/SO(3) 与近 180° 数值稳定对齐、Swing-Twist 分解、保真时间轴与遮挡隔离重采样 |
| `motionbridge/mapping/` | `Mapper` 抽象接口（为 v0.2 自动映射预留）与 `ConfiguredMapper`（v0.1 配置驱动与错误诊断） |
| `motionbridge/kinematics/` | 任意拓扑序与任意非单位 `rest_local_rotations` 通用 FK、最小弧方向 Swing 求解、参考姿态与位置 IK、零泄露 SLERP/PCHIP 与可选非破坏 R5 |
| `motionbridge/pipeline/` | `build_motion_condition`、`build_initial_pose`、配置驱动运行与统一审计评估 |
| `motionbridge/backends/` | `MotionBackend` 接口、`DeterministicBackend`、`UniMateAdapter`（含 WSL2/Conda 隔离 worker）、`TopXAdapter`（含隔离 worker） |
| `motionbridge/export/` | 历史兼容 `motion.npz` 桥接导出、Blender 无头 `.blend/.glb/.fbx` 导出与回读验证 |
| `motionbridge/cli.py` | 一键式配置驱动命令行工具（`inspect` / `prepare` / `generate` / `export` / `verify`） |
| `configs/motionbridge/` | X-Bot 52 骨架、Simple_Test 代理、显式映射与运行配置示例 |
| `tests/motionbridge/` | CPU 契约单测、合成双翼非人形骨架测试、零泄露测试、适配器干跑审计及 3 段真实视频确定性回归测试 |

## 快速开始（无 Agent 复现）

```bash
# 1. 检查配置、源观测覆盖率、骨架拓扑与后端能力声明
python -m motionbridge.cli inspect --config configs/motionbridge/example_run.yaml

# 2. 生成标准化 observation / condition / initial_pose（同源共享输入）
python -m motionbridge.cli prepare --config configs/motionbridge/example_run.yaml --out runs/prepare

# 3. 同一份 MotionCondition 与初值分别运行三种后端
python -m motionbridge.cli generate --condition runs/prepare/condition --backend deterministic --config configs/motionbridge/example_run.yaml --out runs/deterministic
python -m motionbridge.cli generate --condition runs/prepare/condition --backend unimate       --config configs/motionbridge/example_run.yaml --out runs/unimate
python -m motionbridge.cli generate --condition runs/prepare/condition --backend topx          --config configs/motionbridge/example_run.yaml --out runs/topx

# 4. 校验输出（有限性、骨长误差、时间轴、锁定残差与非目标肢体漂移）
python -m motionbridge.cli verify --run runs/deterministic
python -m motionbridge.cli verify --run runs/unimate
python -m motionbridge.cli verify --run runs/topx

# 5. 导出可编辑 Blender 动画（.blend / .glb / .fbx）并执行回读校验
python -m motionbridge.cli export --run runs/topx --config configs/motionbridge/example_run.yaml --out runs/topx/blender --render-preview
```

纯 CPU 环境可执行 `--dry-run` 审计特征维度、父子槽位、掩码分布与缺失资产提示，无需安装 PyTorch 或 GPU 权重：

```bash
python -m motionbridge.cli generate --condition runs/prepare/condition --backend unimate --dry-run --out runs/dry_unimate
python -m motionbridge.cli generate --condition runs/prepare/condition --backend topx    --dry-run --out runs/dry_topx
```

## 深入文档

- [数据契约规范（DATA_CONTRACT.md）](DATA_CONTRACT.md)
- [后端适配器契约（ADAPTER_CONTRACT.md）](ADAPTER_CONTRACT.md)
- [旧实验代码迁移对照（MIGRATION.md）](MIGRATION.md)
- [v0.1 工程验收报告](../../experiments/motionbridge/20261226-motionbridge-v01-r01/REPORT_zh.md)

## v0.1 边界与后续 v0.2 预留

- **已实现（v0.1）**：统一数据契约、无 pickle 目录包序列化、配置驱动显式映射、通用拓扑/非单位 Rest FK/IK、零泄露 SLERP/PCHIP、三大后端统一调度与 Blender 回读导出。
- **仅预留接口（v0.2+）**：
  - `Mapper.resolve(proxy, target, config) -> MappingSpec`：自动图/几何/语义映射（低置信拒绝）；
  - 新 MoCap 读取器（自动首帧标记、刚体姿态、多机位）统一输出 `MotionObservation`；
  - 置信度分层引导、自适应 `t_start` 与接触约束；
  - 非人形实体代理（鸟类/四足）真实闭环验证。
