# UniMate 新实验

- [历史实验与复跑说明](../../unimate/EXPERIMENTS.md)
- [通用规范](../RUN_TEMPLATE.md) · [配置模板](_template/run.json)

复制整个 `_template` 为 `YYYYMMDD-短任务-设备-r01`，在新目录内登记与运行，重试用 `r02`，保留第一轮。归档已完成的配置信息时补写至 [总清单](../runs.json)。

先核对 canonical 与 annotation、Root、Facing Pair、关节顺序和预处理版本；再用单条输入检查 seed、帧数、FPS、CFG 和导出动作。原函数/批驱动写死路径时，只修改 run 内脚本副本，不直接指向旧输出。优先用已有 canonical + 单条 prompt，不先跑 318 条。


## 新实验记录

- [20261204-motion-expansion-5060-r01](20261204-motion-expansion-5060-r01/README.md)：Go2 / 修骨羊，5 组技术通过，最长 310 帧；质量有限通过。
