# 20261204-motion-expansion-5060-r01 中间产物索引

本轮中间产物保留在既有验证目录中（未移动路径）：

- `outputs/<tag>/motion_expand/motions/`：原始分段扩展采样 NPY（Go2 18 关节、Sheep 24 关节）
- `roundtrip/<tag>/`：GLB/FBX Blender 空场景双格式重导入摘要 `summary.json`、`per_frame_skin.csv` 与求值网格缓存（大型 `geometry.npz` 已分卷归档至飞书云盘）
- `analysis/<tag>/`：接缝 ±5 帧窗口 `seam_windows.csv`、逐帧轨迹 `per_frame.csv` 与 `metrics.json`
