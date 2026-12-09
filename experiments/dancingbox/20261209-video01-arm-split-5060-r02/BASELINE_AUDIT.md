# M0 · r01 历史基线审计

四个历史对照的图像和 Pi3 点图分别与原始压缩包的 136 个成员逐文件 SHA256 一致。B_v01 的冻结副本与活动目录 `video_segments.npy` 哈希一致。三个分段版的掩膜及点击哈希均与 r01 登记值相符。A_v01 点击与原始整臂点击一致。输入与历史产物的 [完整哈希清单](audit/source_inventory.json) 保留原路径和传播日志位置。

| 版本 | 原始设置 | M0 画面 | ID3 为空 | 主要重叠 帧数（阈值／最大连通域） | 最大交集 px（阈值／最大连通域） |
| --- | --- | --- | --- | --- | --- |
| A_v01 | ID2 整左臂 | 肩、上臂、前臂和木质手掌整体可见 | 单对象 | 单对象 | 单对象 |
| B_v01 | M0 分段点击 | ID2 上臂、ID3 前臂，排除木质手掌 | M20–35 | 32／31 | 2805／1620 |
| B_v02a | M0 加负点 | 部件身份相同 | M20–35 | 32／30 | 2893／1629 |
| B_v02b | M0 调前臂正点并加负点 | 部件身份相同 | M20–36 | 31／29 | 2885／1629 |

`video_segments.npy` 是原始 logits > 0 的二值结果。逐对象点云使用 8 邻域最大连通域。复算后，A_v01 的 204 组、每个 B 版的 272 组 XYZ 及置信度数组均与历史导出逐元素相等，各版 68 个 PLY 的 header 顶点数与逐对象最大连通域像素总数一致。两种口径分别统计，PLY 顶点数核对刻画导出规模，几何对应以逐对象 NPY 为依据。

M0 的两段轮廓另由原图徒手描画并计算近似 IoU，证据见 [独立轮廓核对](audit/polygon_checks.csv)。整臂 A_v01 包含肩和手掌，遮挡后还会分成多个可见连通块。A 的轮廓仅用于报告越界和覆盖率。

[基线逐帧表](audit/baseline_metrics.csv) · [面积与交集曲线](audit/baseline_comparison.png) · [阈值掩膜对照](overlays/audit/historical_threshold_masks.png) · [最大连通域对照](overlays/audit/historical_largest_cc_masks.png) · [历史点云复算](audit/historical_point_check.json)