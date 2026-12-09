# SAM2 与点云产物

- `B_v03{a,b,c}/full/threshold_masks.npz` 储存 SAM2 logits > 0 的原始布尔结果。
- `B_v03{a,b,c}/full/largest_cc_masks.npz` 按每帧、每对象取 8 邻域最大连通域。两种文件均含 `mocap[68]`、`ids[4]` 与 `masks[68,4,504,504]`。ID0 桌，ID1 躯干，ID2 左上臂，ID3 左前臂。
- `B_v03{a,b,c}/full/point_clouds_lcc.npz` 以 `frame_obj[136,2]` 和 `offsets[137]` 定位每帧两段点云。切片对应 `xyz[N,3]`、原始 Pi3 置信度 logits `confidence[N]` 和处理图像坐标 `xy[N,2]`。保留有效有限值，两个对象若重叠，各自保留相同点以便审计。
- `B_v03b/smoke/` 保存 M40–42 三帧。 `B_v03b/repeat/` 保存独立复测 68 帧。
- [点云投影](../audit/geometry_b_v03b.png)展示 M0、M40、M47、M53 和 M67，使用原始 Pi3 坐标，无单位标定。
- [SHA256 和文件大小](../manifest.json)含本机二进制和全帧叠图。