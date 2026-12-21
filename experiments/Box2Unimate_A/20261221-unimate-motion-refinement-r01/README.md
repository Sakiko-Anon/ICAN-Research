# 稀疏运动补全与插值引导的生成式修正：`20261221-unimate-motion-refinement-r01`

本实验在 **X-Bot 52 关节（`f60` 单窗口，30 FPS）** 上系统评估了三类数据（`D1` 8 段数字真值、`D2` 6 段真实视频 `M5` 代理、`D3` 12 段独立于 UniMate 的自然全身动作：6 段开发集 + 6 段留出测试集），共完成 **768 组 UniMate GPU 采样**、**884 组 CPU 插值基准**、**6 段 6 栏同步对比视频** 及 **12 组 Blender 4.0.2 `.blend`/`.glb`/`.fbx` 导出校验**。

## 核心结果

- **插值引导 `ICPlan` Flow Matching 修正（`R4_pchip_t075`，耗时仅 `2.7s`）大幅碾压纯噪声 `R2`（`11.2s`）**：在留出测试集（`N07–N12`，4 种子）上，误差降低 **3×～7.5×**、旋转误差降低 **4.6×～15.3×**、边界跳变降低 **8.4×～17.7×**、`jerk_p95` 降低 **8×～21×**（叠加 `R5` 降低 **74×**）、种子标准差从 `0.057 BU` 收敛至 `0.002–0.005 BU`（**11×～29× 更稳**）。
- **与原始 `R1_PCHIP` 对比**：在 `K3_9` 短间隔关键帧上 `R1_PCHIP` 仍最优（`0.0514` vs `0.0552 BU`）；在 **1.0s 连续缺失（`G3_30`）** 上，`R4+R5` 均值略优 `R1_PCHIP`（`0.1468` vs `0.1477 BU`，`3/6` 片段获胜），在开发集 `N01_walk` 与 `N06_arm_swing_step` 上高强度 `t_start=0.25` 分别改善 **`-5.8%`** 与 **`-11.8%`**。

## 目录导航

- [TASK.md](TASK.md)：实验范围与数据集划分
- [METHOD.md](METHOD.md)：UniMate `ICPlan` 线性流匹配修正公式与零泄露说明
- [REPORT_zh.md](REPORT_zh.md)：通俗中文完整报告（回答全部 6 个核心问题）
- [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)：修复 Bug（`root[0,2]`、`PCHIP 2π` 跳变）与模型固有局限
- [COMMANDS.md](COMMANDS.md)：完整复现命令
- `metrics/`：单元测试、全部 CPU/GPU 指标 JSON/CSV、Blender 导出审计
- `comparisons/`：`plots/`（4 张汇总图）、`videos/`（6 段对比视频）、`contact_sheets/`（6 张拼接图）
- `animations/`：12 组 `.blend`/`.glb`/`.fbx` 及回读校验 JSON
- `ARTIFACT_MANIFEST.csv` / `manifest.json`：完整资产清单与 SHA256
