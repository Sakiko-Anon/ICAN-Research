# 失败尝试、缺陷修复与已知局限分析（`20261226-motionbridge-v01-r01`）

## 1. 开发与验收过程中发现并修复的实际问题

| 序号 | 阶段 | 暴露现象 | 根因定位 | 修复方案与验证 |
|---:|---|---|---|---|
| 1 | M2 确定性回归 | `tpose-arms` 首次即通过，但 `standing-lifting_arm` 与 `standing-leg-knee` 均出现完全相同的 `FK RMS = 0.03624 BU` 偏差 | `solve_direction_swing_rotations` 仅将覆盖后的世界旋转传播给直接子节点（如 `LeftHand`），未递归传播给孙节点（15 根手指骨），导致站立参考姿态下手指在局部被反旋回水平方向 | 引入 `propagated_mask` 沿拓扑序向整个后代子树传播父骨世界旋转并保持基础局部旋转；修复后全部 3 段视频 × 3 方法回归精度达到 `1.9e-16 ~ 3.7e-8 BU` |
| 2 | M1/M2 数值单测 | `mat_geodesic_deg` 与 `dual_wing_rig` 方向角测试在 `0°` 附近出现 `1.207e-6°` 地板误差；`align_vectors` 在 `eps=1e-8` 近 180° 处偏离 `1e-9` | `arccos(1 - 2.22e-16)` 在 float64 下固有精度损失为 `sqrt(2*eps) ≈ 1.2e-6°`；原 `align_vectors` 在 `d < -1 + 1e-10` 过早切入任意正交轴分支 | `quat_geodesic_deg` 改为 `2*arcsin(||a-b||/2)`，`mat_geodesic_deg` 改为 Frobenius 范数公式，`align_vectors` 改按 `||cross(a,b)||` 与 `arctan2` 分支；全量几何单测通过且精度提升 5 个数量级 |
| 3 | M3 UniMate 首次 GPU 冒烟 | WSL2 `unimate` 环境报 `OSError: google/flan-t5-base does not appear to have a file named pytorch_model.bin` | 子进程设置了 `HF_HUB_OFFLINE=1`，但未将本机离线缓存目录 `HF_HOME=/home/felix/hf-cache` 透传进 WSL2 worker | 在 `UniMateAdapter` 增加可选配置项 `hf_home`（不在核心库写死个人路径），由 `example_run.yaml` 配置透传；重跑即成功 |
| 4 | M3 TopX 首次 GPU 冒烟 | WSL2 `topx` 环境报 `ModuleNotFoundError: No module named 'yaml'` | `motionbridge/io/pose.py` 与 `pipeline/run.py` 顶层强导入 `yaml`，而既有 `topx` Conda 环境仅安装了 NumPy/SciPy/PyTorch | 将 `import yaml` 改为仅在读写 `.yaml/.yml` 文件时延迟导入；重跑 TopX 立即成功，且验证了核心包零额外依赖 |
| 5 | M3 指标审计 | `standing-lifting_arm` 下 `DeterministicBackend` 的 `inactive_limb_drift_rms` 误报为 `0.244 BU` | 指标函数仅排除了 `driven_pos_joint_ids`（`LeftArm/LeftForeArm/LeftHand`），将随左手同步抬起的 15 根手指骨误计入“非目标肢体” | 按骨架拓扑自动排除驱动关节的全部后代子树（含手指/脚趾）；修复后 Deterministic 非目标漂移为精确 `0.000000 BU`，UniMate/TopX 为真实非目标肢体漂移 `0.0144 / 0.0106 BU` |

## 2. 本轮刻意保留的边界与未实现项（非缺陷，符合任务书范围）

1. **显式配置映射（非自动映射）**：v0.1 采用 `ConfiguredMapper` 显式配置；自动图匹配、功能语义骨架与低置信拒绝仅预留 `Mapper.resolve(...)` 抽象接口（留待 v0.2）。
2. **轴向扭转不可辨识**：由 DancingBox PCA BBox 主轴求得的最小弧 Swing 旋转在几何上无法辨识绕骨轴扭转（如前臂旋前/旋后），v0.1 在 `MotionCondition.twist_observable` 与适配器告警中显式标明，不伪装为完整 3D 旋转真值。
3. **长序列窗口拼接未宣称解决**：`UniMateAdapter` 严格限制在 60 特征帧单窗（显式区分 60 vs 61 帧，超出即拒绝）；`TopXAdapter` 严格限制在 `<= 240` 帧。
4. **未新增大规模科研消融或真人盲标真值**：历史 M5/M6/M7 回归仅验证工程一致性，不构成对真实世界捕捉精度的独立评测。
5. **非人形实拍代理闭环尚未执行**：本轮仅用合成双翼非人形骨架验证了通用拓扑与非单位 Rest 解算；鸟类/四足实体代理实拍闭环留待下一阶段（且需先为对应骨架生成 Llama-3 `joint_sem` 缓存）。
