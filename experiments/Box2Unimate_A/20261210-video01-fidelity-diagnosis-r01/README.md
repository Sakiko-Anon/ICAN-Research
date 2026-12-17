# Video_01 动作保真度诊断

本轮离线复核 T-004 / RQ-004 的冻结左臂输入、两条确定性 X-Bot IK 和 12 条历史 UniMate 轨。技术链路执行完成，IK 实拍保真和当前 UniMate 主路线未通过验收。人工校正和新的模型采样等待输入语义复核。

- [实验报告](REPORT_zh.md) · [任务书](TASK.md) · [配置](config/protocol.json) · [复现命令](COMMANDS.md) · [失败分析](FAILURE_ANALYSIS.md)
- [同步验收视频](https://gcntfe9jqoe9.feishu.cn/file/IClNbimMVoOas2xb5S0cxI74n4g) · [坐标审计视频](https://gcntfe9jqoe9.feishu.cn/file/TitKbfYmKo6yT0xsnAAcRPQPnrc) · [腕肘诊断视频](https://gcntfe9jqoe9.feishu.cn/file/LiihbJuYJolYubxFg2xcXWY5nOf)
- 全帧 IK [GLB](https://gcntfe9jqoe9.feishu.cn/file/Cw6DboY0BoKHgsxVwHmcyNtTn5b) · [FBX](https://gcntfe9jqoe9.feishu.cn/file/VUxBbGaDZof5e2xII3IcrhTHnPd) · [MP4](https://gcntfe9jqoe9.feishu.cn/file/IZtVbGzkXoA6D6xaoZacW9YCnYc)
- Sparse Linear IK [GLB](https://gcntfe9jqoe9.feishu.cn/file/Z6PobnvgooxUEGxnfdQc5vmknmh) · [FBX](https://gcntfe9jqoe9.feishu.cn/file/Hn3pbxTFqo11PoxlyyOcfBPhnFg) · [MP4](https://gcntfe9jqoe9.feishu.cn/file/Eikeb9WKpos7lOxxGP7ch9agnCe)
- [飞书云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/ZB10fzLmUlj4YsdXVQgclFimngf) · [历史动画和回读索引](outputs/animation_assets.json) · [本轮文件与校验](manifest.json) · [冻结输入校验](inputs/frozen_files.json)

![统一时间轴关节角与腕代理偏差](comparison/joint_angle_curves.png)
