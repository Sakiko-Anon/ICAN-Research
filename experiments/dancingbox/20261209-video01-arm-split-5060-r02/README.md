# 20261209-video01-arm-split-5060-r02 · DancingBox 左臂遮挡恢复

实验执行完成，算法验收 **PARTIAL**，CoTracker3 暂缓。B_v03b 在 M40–67 的 28 帧中消除了主要上臂／前臂重叠，但 M47 起的前臂结果持续侵入木质手掌。B_v03c 在 M53 补点后，这项问题仍然存在。

使用本机 WSL2 Ubuntu 22.04.5、RTX 5060 Laptop 8 GB、s1bbox 与 SAM2.1 Hiera Large。输入为 r01 原有的 68 张 Pi3 图像、点图和四组对照。M 代表 MoCap 样本，S 代表处理后视频帧。本段已核实 S = 2M，MoCap 采样率 15 Hz。

- [中文报告](REPORT_zh.md) · [历史基线审计](BASELINE_AUDIT.md) · [遮挡与串段分析](FAILURE_ANALYSIS.md)
- [实验任务与判据](TASK.md) · [实际命令与复测](COMMANDS.md) · [输入溯源](inputs/README.md)
- [统一逐帧指标](audit/frame_metrics.csv) · [可见性标注](audit/visibility_annotations.csv) · [失败区间](audit/failure_intervals.csv) · [点云几何](audit/geometry.csv)
- [三个新版本阈值掩膜对照](overlays/comparisons/r02_threshold_masks.png) · [最大连通域对照](overlays/comparisons/r02_largest_cc_masks.png) · [历史基线曲线](audit/baseline_comparison.png)
- [点云与输出格式](outputs/README.md) · [完整产物索引和哈希](manifest.json)

绿色为 ID2 上臂，红色为 ID3 前臂，黄色为交集，青色为 A_v01 的粗整臂轮廓。本机同目录保存带原图的检查图、三个版本各 68 帧的两种叠图、模型掩膜与点云。Git 档案中的预览保留颜色叠加和轮廓，原始拍摄画面留在本机。