# 分臂输入 UniMate 拼接复跑

执行完成，12 条 X-Bot 动画和四条同步视频已回读。在同一批 115 个有双段观测支撑的姿态上，对同一分臂腕代理评分，分臂输入令 12/12 路世界腕 RMS 下降。新结果的 RMS 为 0.589–0.685 BU。低值为 dense_43 / conditioned_sliding。余弦/SLERP 连续性通过 2/4，FK 条件滑窗通过 0/4。

- dense_42 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/T8uabw3ogoOFEKxfH1LcjYMDnid) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/ZvudbGv0xoTKzgxVcGncGgKGnPc) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/S4JtbM2MkoF9AZxqvYrcEGz2n7d)
- dense_43 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/IeHsbfgyhoBiNIxORO4cE8xSnrd) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/ZvXYbZKefoxr1Gx0NtDcDiyHn1e) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/Xh92bEw52oME64x9rjTcwUtTnv2)
- sparse_42 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/VEJ1bXIkGoZ6J3xeALecWiFZnAc) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/YwIebRjTJohKhfxT7P7cqceAneg) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/A5iFb4kg4o27gjxlquWcsSotn5c)
- sparse_43 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/TDribD49CoYG7Ex5pRTc3trdniA) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/IorUb306YogVdwxumhEc3L1anUg) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/O67fb6FFBoFGe7xH5ogcZCoOnNf)

[正式报告](REPORT_zh.md) · [复现](COMMANDS.md) · [指标](outputs/metrics.csv) · [输入](inputs/source_manifest.json) · [归档](https://gcntfe9jqoe9.feishu.cn/drive/folder/XZNVf4VRUl6RwHdqpZ7cFsUInBg)

![源支撑与生成左上臂角度](outputs/split_angle_comparison.png)
