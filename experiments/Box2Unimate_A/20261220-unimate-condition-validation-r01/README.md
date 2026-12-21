# UniMate 运动表示与控制接口验证：`20261220-unimate-condition-validation-r01`

本实验对 `Box2UniMate_A`（X-Bot 52 关节，`unimate_uniml3d_f60_v3`，30 FPS，`f60` 单窗口）进行了从源码审计、数字真值回环、官方接口对照到 `A0–A5` 约束消融与确定性插值公平对比的完整验证。

## 核心结论速览

1. **已定位并彻底修复历史 RIC–FK 解耦问题**：
   - UniMate 的 `features[t, j, 3:9]`（`j >= 1`）存储的是**父节点 `parents[j]` 的局部旋转**，且 `features[t, 0, 3:9]`（`root_facing_quat`）被 FK 解码器直接忽略；`RIFKE_pos`（`0:3`）也从未被 FK 解码器读取。
   - 历史 `Box2UniMate_A` 仅锁定末端 `0:3` 与根 `[1,3..8]`，导致所有实际关节旋转均处于自由采样状态（`S03` 中甚至错举了**右臂**）。
   - 修复为 HML 子槽位旋转约束（`A2`/`A3`/`A4`）后，目标链旋转误差直接降至 **`0.0000°`**；再加上非目标关节姿态约束（`A5`，含 `Spine2` 三个子副本），全部 14 段（8 段数字真值 + 6 段真实 `win60`）Dense `win60` 的 `FK RMS`、`RIC–FK gap` 和非目标肢体误动全部降至 **`0.0000 BU`**。
2. **明确发现 UniMate 原生替换式 ODE 的稀疏关键帧局限**：
   - 在官方原生 `--inbetween` 接口 `(B, 1, 1, T)`（`U2`）与 `A5 Sparse` 中，即使关键帧处锁定全部 52 关节完整姿态，紧邻关键帧的未观测帧仍瞬间跳回模型先验姿态，造成剧烈锯齿抖动（`S01–S08`: `nkf_all = 0.1889 BU`, `jerk_p95 = 19,632.9`；真实 6 段: `nkf_all = 0.2111 BU`, `jerk_p95 = 21,753.4`）。
   - 同等关键帧信息下，确定性插值 `M6`（SLERP）与 `M7`（PCHIP）大幅领先（真实 6 段: `0.0049 / 0.0078 BU`, `jerk_p95 = 242.5 / 153.8`；数字真值: `0.0013 / 0.0003 BU`, `jerk_p95 = 56.0 / 5.5`）。

## 目录导航

- [TASK.md](TASK.md)：实验登记与范围
- [INTERFACE_AUDIT.md](INTERFACE_AUDIT.md)：源码与数据接口逐行审计
- [REPORT_zh.md](REPORT_zh.md)：面向团队的通俗中文完整报告（回答全部 7 个问题）
- [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)：自定义代码 Bug 与模型原生局限拆分分析
- [COMMANDS.md](COMMANDS.md)：完整复现命令
- `configs/`：`experiment_config.json`、`blender_export_jobs.json`
- `scripts/`：全部审计、合成、推理、评估、绘图、渲染与导出脚本
- `inputs/`：数字真值索引（`synthetic/manifest.json`）与真实 `win60` 索引（`mocap_reference/manifest.json`）
- `features/`：编码特征（`encoded/`）与 HML 掩码定义（`masks/ablation_mask_specs.json`）
- `runs/`：`U0_roundtrip/`、`U1_full_lock/`、`U2_official/`、`ablations/`、`baselines/`
- `animations/`：16 组可编辑 Blender `.blend`、`.glb`、`.fbx` 资产及回读校验 JSON
- `comparisons/`：`plots/`（5 张诊断曲线）、`videos/`（14 段同步对比视频）、`contact_sheets/`（14 张关键帧拼接图）
- `metrics/`：全部量化指标 JSON/CSV
- **飞书云盘大文件归档**：[20261220-unimate-condition-validation-r01 云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/WC1Qf7xYRlMMfOdNdO1cOLuBnD9)（32 份文件，229.56 MB：14 段 H.264 对比视频 + 1 段汇总集锦 + 16 组 Blender `.blend/.glb/.fbx` 分卷 ZIP + `features`/`U0`/`U1`/`U2`/基线 ZIP + 336 组消融分卷 ZIP + `README_drive.txt`，每包 ≤ 17 MB 独立可解压）
- `ARTIFACT_MANIFEST.csv` / `manifest.json`：产物清单与 SHA256 校验
