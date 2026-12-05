# 20261204-sheep-keyframe-inbetween-5060-r01 中间产物索引

- `references/`：独立两端点特征文件 `*_endpoint_features.npy`（槽 0 与 59，端点物理速度置零）
- `controls/`：同端点关节 SLERP + 根平移线性对照 NPY
- `outputs/`：8 个两关键帧模型运行（jump/bow × raw/aligned × seed 42/43）、2 个反事实与 1 个无端点文本对照的原始 NPY 与安全审计 JSON
- `exports/geometry/`：8 个导出 GLB 的 Blender 求值顶点（二进制已打包归档飞书云盘）
