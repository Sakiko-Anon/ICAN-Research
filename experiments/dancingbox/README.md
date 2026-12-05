# DancingBox 新实验

- [历史实验与复跑说明](../../dancingbox/EXPERIMENTS.md)
- [通用规范](../RUN_TEMPLATE.md) · [配置模板](_template/run.json)

复制整个 `_template` 为 `YYYYMMDD-短任务-设备-r01`，在新目录内登记与运行，重试用 `r02`，保留第一轮。归档已完成的配置信息时补写至 [总清单](../runs.json)。

原视频、点击标注、采样后的帧映射必须对应同一段。分阶段输出 MoCap → MoGen → Retarget，先使用已有 BBox 做 MoGen 对照。旧 p2_mocap.sh / camera_mocap.sh 内有 `rm -rf`，隔离新工作目录并检查全部路径前，不执行旧脚本。
