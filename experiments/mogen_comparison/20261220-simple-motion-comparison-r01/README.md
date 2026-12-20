# 20261220-simple-motion-comparison-r01 — 低遮挡短视频完整链路对比实验

- **实验编号**：`20261220-simple-motion-comparison-r01`
- **日期**：2026-12-20
- **目标模型**：Mixamo `X-Bot`（52 关节，保留原始 T-pose Rest Pose）
- **输入视频**：`Input_Videos/Simple_Test/`（6 段 1920×1080、30 FPS、正立拍摄）
- **完整中文报告**：[REPORT_zh.md](REPORT_zh.md)
- **复现命令**：[COMMANDS.md](COMMANDS.md)
- **失败尝试与误差分析**：[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)

## 执行与结论分离

- **技术链路状态**：**PASS**（6 段视频全部完成 Pi3 等比例 672×378、SAM2.1 多段分离、CoTracker3、3D PCA OBB、M1 12 路、M2/M3 48 路、M4 6 路、M5/M6/M7 确定性动画、指标评估、8 栏同步对比视频、汇总预览 `summary_overview.mp4` 及 Blender `.blend/.glb/.fbx` 导出与回读校验）。
- **研究结果结论**：**生成式方法本轮未优于确定性基线。** 在低遮挡短视频上，分段动捕 + 直接 IK（M5）及共享稀疏关键帧的 Linear/Smooth 插值（M6/M7）准确复现了全部 6 段动作（含立正与 T-pose 初始姿态、左右肢体、反向双臂及抬腿屈膝），无多余肢体运动且骨长零误差；UniMate（M2/M3）即便在干净单窗口下仍存在严重 RIC–FK 解耦（`RIC=0.0000` vs `FK=0.33–0.37 BU`），全长拼接接缝跳变达 `0.26–0.76 BU`；DancingBox 原生（M1）受归一化高度影响普遍生成蹲姿且存在显著 seed 方差；MoCapAnything V2（M4）在极简木偶上高频抖动与转身误动最严重（`Jerk P95 = 2515.5 BU/s³`）。
- **解释边界**：无独立 3D 关节真值；所有相对 M5 的指标仅代表与分段动捕 IK 代理的一致性，而非真值准确率。88 张原视频关键帧及人工标注模板已导出至 `comparisons/annotation_keyframes/`。

## 关键预览

- 6 段视频中帧总览：[ALL6_midframe_overview.jpg](comparisons/contact_sheets/ALL6_midframe_overview.jpg)
- 汇总预览视频：`comparisons/summary_overview.mp4`
- 分视频对比视频：`comparisons/videos/<video>_comparison.mp4`
- 汇总指标看板：[summary_dashboard.png](comparisons/plots/summary_dashboard.png)
- 静止视频误动对比：[idle_drift_comparison.png](comparisons/plots/idle_drift_comparison.png)
- 关键关节角度曲线：`comparisons/plots/<video>_angles.png`
- 末端轨迹曲线：`comparisons/plots/<video>_trajectories.png`
- 完整量化指标：[all_metrics.json](metrics/all_metrics.json) · [summary_table.csv](metrics/summary_table.csv)
- 资产清单：[ARTIFACT_MANIFEST.csv](ARTIFACT_MANIFEST.csv)
