# MotionBridge v0.1 工程验收报告（`20261226-motionbridge-v01-r01`）

**日期：** 2026-12-26  
**任务编号：** `20261226-motionbridge-v01-r01`  
**代码基线：** `4d204fb815d6eca8e8b9e8f35277862f841b0e42`  
**总验收结论（严格区分三层结论）：**
- **执行状态**：**PASS** — CPU 单测 20/20、3 视频 × 3 方法历史确定性回归 9/9、3 后端（Deterministic / UniMate / TopX）同源条件实跑 3/3、Blender 4.5.10 LTS `.blend/.glb/.fbx` 导出与回读 3/3 全部执行成功。
- **工程正确性**：**PASS** — 数据契约、无 pickle 目录包、无硬编码关节编号、任意非 BFS / 非单位 Rest 通用 FK、零隐藏帧泄露、轴向扭转不可辨识声明、动态 HML 子槽位映射与 KTJD-17 位置/旋转解耦均通过自动化测试与实测核验。
- **动画质量与研究边界**：**仅完成工程链路重构验收，不构成独立三维 MoCap 精度评测或新科研消融**。三后端在 `standing-lifting_arm` 60 帧窗口上均准确复现左臂侧举且保持直立姿态与固定骨长，但：（1）现有 M5 对比仅属于代码回归，不代表真实捕捉真值精度；（2）方向驱动的最小弧 Swing 无法辨识前臂/手腕轴向扭转；（3）v0.1 仅使用显式配置映射，自动拓扑映射与非人形实拍闭环留待 v0.2。

---

## 1. 工程交付概览

本轮将分散在 6 组历史实验中的核心算法抽取整合为独立包 [`motionbridge/`](../../../motionbridge/)，做到核心库**零硬编码 X-Bot 索引、零硬编码本机路径、零 PyTorch 顶层强依赖、零运行期 Agent 调用**：

1. **六类数据契约 + 独立初值对象**：[`motionbridge/schema/`](../../../motionbridge/schema/)（`ProxySpec`/`SkeletonSpec`、`MotionObservation`、`MappingSpec`、`MotionCondition`、`MotionInitialPose`、`MotionResult` 及 `validation.py`）。
2. **标准化 I/O 与持久化**：[`motionbridge/io/`](../../../motionbridge/io/)（无 pickle 目录包 `metadata.json` + `arrays.npz`、DancingBox 分段 BBox 读取器、稀疏姿态 JSON / MoCapAnything V2 NPZ 读取器）。
3. **几何、配置映射与通用运动学**：[`motionbridge/geometry/`](../../../motionbridge/geometry/)、[`motionbridge/mapping/`](../../../motionbridge/mapping/)、[`motionbridge/kinematics/`](../../../motionbridge/kinematics/)。
4. **统一管线与三后端适配**：[`motionbridge/pipeline/`](../../../motionbridge/pipeline/)、[`motionbridge/backends/`](../../../motionbridge/backends/)（`DeterministicBackend`、`UniMateAdapter`、`TopXAdapter`）。
5. **导出与一键式 CLI**：[`motionbridge/export/`](../../../motionbridge/export/)（`motion.npz` 桥接 + Blender 4.0–4.5 无头导出与回读）、[`motionbridge/cli.py`](../../../motionbridge/cli.py)。
6. **配置与文档**：[`configs/motionbridge/`](../../../configs/motionbridge/) 与 [`docs/motionbridge/`](../../../docs/motionbridge/)。

---

## 2. CPU 单元测试验收（20/20 PASS）

完整测试位于 [`tests/motionbridge/`](../../../tests/motionbridge/)，在 Windows Python 3.11.9 纯 CPU 环境下耗时 `3.67 s` 全部通过：

| 验收项 | 测试文件与用例 | 实测结果 |
|---|---|---|
| Schema roundtrip 与无 pickle | `test_schema.py`（3 项） | `ProxySpec` / `SkeletonSpec` / `MappingSpec` / `MotionObservation` / `MotionCondition` / `MotionInitialPose` / `MotionResult` 全量往返无损；`allow_pickle=False` 强制校验；NaN 掩码、非递增时间戳及非法 `twist_observable` 声明均被拦截 |
| 坐标、近 180° 对齐、时间轴与遮挡边界 | `test_geometry.py`（5 项） | 随机与近 180°（含 `eps=0, 1e-12, 1e-8, 1e-5`）对齐正交且精确；四元数与 6D 列往返误差 `<1e-11°`；Swing-Twist 准确分离 `0°` Swing 与 `60°` 不可辨识 Twist；未标定 Pi3 到米制转换默认拒绝；遮挡帧 `S=10` 两侧重采样帧严格标记无效 |
| 无硬编码索引与映射错误诊断 | `test_mapping.py`（2 项） | 对 X-Bot 52 关节施加随机非 BFS 排列并全量重命名后，按 ID 对齐的 FK 位置最大差异 **`< 1e-12 BU`**；缺失关节（`MISSING_JOINT`）、反向边（`REVERSED_EDGE`）、冲突边（`CONFLICTING_EDGE`）与跨多段边（`UNSUPPORTED_MULTI_HOP_CHAIN`）均返回明确错误码 |
| 不同骨长与非单位 Rest 合成骨架 | `test_kinematics.py`（`dual_wing_rig`） | 5 关节非人形双翼骨架（`root_idx=2` 非 BFS、4 种不同骨长、`15°/25°/-35°` 非单位 `rest_local_rotations`）仅改配置即解算成功：零运动精确还原 Rest Pose（`<1e-12`），骨长误差 `<1e-12 m`，方向误差 `<1e-10°`，`twist_observable` 全 `False` |
| 零隐藏帧泄露 | `test_kinematics.py`（`test_zero_hidden_frame_leakage`） | 随机篡改全部非关键帧源观测后，`MotionCondition`（隐藏槽位均置 `NaN`）与 SLERP / PCHIP `MotionInitialPose` 均逐比特一致（`atol=1e-15`） |
| 源观测读取、遮挡隔离与 MAV2 冒烟 | `test_observations.py`（3 项） | 正确读取真实 `standing-lifting_arm`（`length_unit="uncalibrated_pi3"`、`root_translation_observed=False`、启发式 `conf_median` 与概率置信度分离）；单部件遮挡不污染相邻部件；稀疏姿态 JSON 与真实 `M4_mocapanything_v2/motion.npz`（129 帧 52 骨）CPU 导入解算通过 |
| 模型适配器干跑（Dense + Sparse） | `test_adapters.py`（2 项） | UniMate 验证动态父→子槽位（`Hips` 3 子槽自动锁定）、`vel_channel_locked_count=0`、60/61/`>61` 帧显式契约；TopX 验证 `[T,J,17]`、`i_start=38/50=0.76`、位置-only 脱耦告警、`>240` 帧拒绝及缺失 `joint_sem` 准备指引 |

---

## 3. 历史确定性链路回归（3 段真实 Simple_Test × M5/M6/M7，9/9 PASS）

使用 `20261220-simple-motion-comparison-r01` 的相同 DancingBox 分段 BBox 产物、相同映射、相同参考姿态（`standing` / `tpose`）、相同 30 FPS 时间轴与相同 stride-8 关键帧策略，对比 `MotionBridge` 确定性管线与历史 `M5_direct_ik`、`M6_linear`（SLERP）、`M7_smooth`（PCHIP）输出（原始数据见 [metrics/deterministic_regression.csv](metrics/deterministic_regression.csv)）：

| 真实视频（全长 30 FPS） | 方法 | 参考姿态 | 帧数 | 历史精度 | FK RMS (BU) | FK Max (BU) | 旋转均值差 (°) | 骨长最大误差 (BU) | 结论 |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `standing-lifting_arm` | `M5_direct_ik` | `standing` | 129 | `float64` | `2.86e-08` | `1.12e-07` | `9.78e-08` | `1.67e-16` | **PASS** |
| `standing-lifting_arm` | `M6_linear` | `standing` | 129 | `float64` | `3.00e-08` | `1.14e-07` | `1.32e-07` | `1.94e-16` | **PASS** |
| `standing-lifting_arm` | `M7_smooth` | `standing` | 129 | `float64` | `3.24e-08` | `1.20e-07` | `1.36e-07` | `1.67e-16` | **PASS** |
| `standing-leg-knee` | `M5_direct_ik` | `standing` | 176 | `float64` | `1.95e-16` | `9.45e-16` | `8.18e-16` | `3.33e-16` | **PASS** |
| `standing-leg-knee` | `M6_linear` | `standing` | 176 | `float64` | `1.89e-16` | `9.29e-16` | `7.68e-16` | `3.33e-16` | **PASS** |
| `standing-leg-knee` | `M7_smooth` | `standing` | 176 | `float64` | `1.93e-16` | `9.33e-16` | `8.34e-16` | `2.78e-16` | **PASS** |
| `tpose-arms` | `M5_direct_ik` | `tpose` | 221 | `float64` | `3.67e-08` | `1.60e-07` | `1.58e-07` | `2.50e-16` | **PASS** |
| `tpose-arms` | `M6_linear` | `tpose` | 221 | `float64` | `2.92e-09` | `1.70e-08` | `2.83e-09` | `2.50e-16` | **PASS** |
| `tpose-arms` | `M7_smooth` | `tpose` | 221 | `float64` | `3.20e-09` | `1.78e-08` | `3.48e-09` | `2.22e-16` | **PASS** |

> **微小残差说明**：全部 9 组均远低于冻结阈值（`FK RMS <= 1e-5 BU`、`rot <= 1e-3°`、`bone_len <= 1e-6 BU`）。`standing-leg-knee` 因 `interval=6` 对应时间戳 `0.2, 0.4, 0.6` 无舍入误差，达到 `1.9e-16 BU` 机器零；另两段因 `frame_mapping.json` 中 `timestamps_s` 保留 6 位小数（如 `0.166667` vs `5/30`），产生 `~3e-8 BU` 级别可解释舍入差。此回归仅验证重构代码与历史确定性基线一致，**不作为真实捕捉准确率证明**。

---

## 4. 三后端同源条件 GPU 冒烟与 Blender 导出验收（3/3 PASS）

### 4.1 共享输入溯源

三条路线消费**完全相同**的 `standing-lifting_arm` 60 帧窗口（`S=32..91`, `t=1.067..3.033s`, 30 FPS）输入包：
- `observation_sha256`：`29fc6ac539b78bf76c1ab5b42e97d131cc17556116dc121769bd052f6d8b5654`（26 帧源观测，3 部件 100% 有效，`uncalibrated_pi3`）
- `condition_sha256`：`82e0adf552f33dfb319bae24a3c2d79c790c34bf0a1c416abb7a075e9a8caf7c`（仅锁定观测驱动的左臂 2 骨段方向 / Swing 旋转 / 派生位置及假设站立根锚点；未观测肢体为 `unconstrained` / `UNKNOWN`，`twist_observable=0%`）
- `initial_pose_sha256`：`789aa488c520ff9743f259bfa7ab96f6cd3b5114059007cff15461848b238218`（零泄露 PCHIP + 站立参考基线初值）
- 文本提示（显式来自配置，非自动推断）：`"a person standing still raises their left arm out to the side"`（TopX 复用官方 Llama-3 `xbot_left_arm_raise_obj.npy` 与 `xbot52_joint_sem.npy`；UniMate 复用离线 `google/flan-t5-base`）。

### 4.2 三后端实测对比表（RTX 5060 Laptop 8 GB + Blender 4.5.10 LTS）

原始指标见 [metrics/backend_smoke_comparison.csv](metrics/backend_smoke_comparison.csv) 与 [metrics/adapter_dry_run_audit.json](metrics/adapter_dry_run_audit.json)（另含稀疏 stride-8 干跑审计）。

| 后端 | 配置 / 种子 | 耗时 (s) | 峰值显存 (MB) | `kept_norm_max_err` | 骨长最大误差 (BU) | 观测臂 FK 方向均值/最大差 (°) | 锁定 FK 位置 RMS (BU) | 锁定局部旋转均值差 (°) | 非目标肢体漂移 RMS (BU) | Direct–FK 差 (BU) | Blender FK / GLB 回读误差 (m) | GLB 旋转回读最大差 (°) | 导出状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Deterministic** | `pchip/ik` | `0.001` | `0.0` | — | `1.67e-16` | `0.047 / 0.285` | `0.000000` | `0.0000` | `0.000000` | — | `1e-6 / 1e-6` | `0.0520` | **PASS** |
| **UniMate** | HML-12, `t_start=0.75`, `cfg=3.0`, `seed=42` | `39.08` | `426.3` | `0.0` | `1.67e-16` | `0.509 / 1.110` | `0.007931` | `0.0000` | `0.014414` | — | `1e-6 / 1e-6` | `0.0658` | **PASS** |
| **TopX** | KTJD-17, `t_start=0.75→0.76 (38/50)`, `cfg=2.0`, `seed=42` | `21.35` | `618.0` | `0.0` | `5.55e-16` | `0.047 / 0.285` | `0.006135` | `0.4277` | `0.010550` | `0.015201` | `1e-6 / 1e-6` | `0.0538` | **PASS** |

> **后端控制语义差异的实证解释**：
> - **UniMate** 在 HML 子槽位锁定**局部旋转**（因此 `locked_rot_mean_deg = 0.0000°`），当未约束的 `Spine2`/`LeftShoulder` 由生成模型微调时，左臂世界方向随之发生约 `0.51°` 的连带偏转，整体无任何控制失真；
> - **TopX** 在 `3:9` 锁定**世界 Rest-Delta 旋转**（因此左臂世界方向精确保持与 Deterministic 相同的 `0.047°`），当未约束的 `Spine2`/`LeftShoulder` 微调时，局部肩关节旋转相应补偿 `0.43°`；`direct_minus_fk_rms = 0.0152 BU`，未出现 Direct–FK 脱耦。
> - 两条生成路线的非目标肢体（右臂、双腿、躯干）相对站立参考姿态仅有 `0.011–0.014 BU` 细微自然微动，无右臂误举或下蹲漂移。

### 4.3 关键帧渲染预览

![three_backends_keyframes](previews/three_backends_keyframes.png)

三行分别为 Deterministic、UniMate 与 TopX 在 `win60` 第 `0 / 20 / 40 / 59` 帧（对应原片 `S=32 / 52 / 72 / 91`）的 Blender 4.5.10 LTS 渲染结果，均可清晰看到左臂从自然下垂平滑侧举至高位再微落的过程，无穿模、拉伸或骨架错位。

---

## 5. 最终验收自检

> **问题**：一个新组员是否能够只更换输入目录、目标骨架与配置，利用同一套 MotionBridge 公共接口运行三种后端，并清楚知道哪些运动信息来自真实观测、哪些来自几何推导、哪些由生成模型补全？

- **可替换输入/骨架/配置**：已通过随机重排+重命名 X-Bot 测试、独立 5 关节非人形双翼骨架测试（非 BFS、不同骨长、非单位 Rest）以及单配置文件驱动 CLI 验证；
- **三后端统一入口**：`inspect -> prepare -> generate (deterministic / unimate / topx) -> verify -> export` 全部跑通且共享同一 `condition_sha256`；
- **信息来源完全可审计**：`MotionObservation`、`MotionCondition`、`MotionInitialPose` 与 `MotionResult` 逐数组、逐关节记录 `observed` / `resampled` / `occluded_interp` / `geometric_derived` / `assumed` / `unknown`、`twist_observable`、`confidence_kind` 与能力告警。
