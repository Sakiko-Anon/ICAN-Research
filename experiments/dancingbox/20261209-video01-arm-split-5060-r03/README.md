# DancingBox 左臂分段 r03

**研究验收：PARTIAL。暂不进入 CoTracker3。** 本机 RTX 5060 完成 A1、A2、B1、B2 和 B1 独立复跑；复用 Pi3 历史数据，没有运行新的 Pi3 或 CoTracker3。

B1（M46 校正）最有效：M46→47 中心变化 87.07→12.18 px；M53/M67 的保守木掌区域由 133/133、235/235 降至 0/133、1/235 px。代价是阈值口径的上臂/前臂主要重叠从 0/28 上升到 8/28，历史接缝和三维对应也未通过。

[完整报告](REPORT_zh.md) · [失败分析](FAILURE_ANALYSIS.md) · [复跑命令](COMMANDS.md) · [输入输出哈希](manifest.json)

- [突变锚点对照](overlays/comparisons/anchor_and_holdout.png)
- [M38–42 历史接缝对照](overlays/comparisons/seam_M38_M42.png)
- [木掌对象消融](overlays/comparisons/palm_ablation.png)
- [逐帧指标](audit/frame_metrics.csv) · [关键帧检查](audit/keyframe_checks.csv) · [几何指标](audit/geometry.csv)

