# UniMate 新实验

- [全项目实验总索引](../README.md) · [历史实验与复跑说明](../../unimate/EXPERIMENTS.md)
- [通用规范](../RUN_TEMPLATE.md) · [配置模板](_template/run.json)

复制整个 `_template` 为 `YYYYMMDD-短任务-设备-r01`，在新目录内登记与运行，重试用 `r02`，保留第一轮。归档已完成的配置信息时补写至 [总清单](../runs.json)。

先核对 canonical 与 annotation、Root、Facing Pair、关节顺序和预处理版本；再用单条输入检查 seed、帧数、FPS、CFG 和导出动作。原函数/批驱动写死路径时，只修改 run 内脚本副本，不直接指向旧输出。优先用已有 canonical + 单条 prompt，不先跑 318 条。

## 正式实验记录（7 轮）

| 实验 ID | 主题与状态 | 入口 |
| --- | --- | --- |
| `20261204-farm-rig-5060-r01` | Farm Animal Pack 脚链拓扑修复与 Blender 蒙皮核验（技术通过，展示候选仍有过渡穿地） | [报告](20261204-farm-rig-5060-r01/kimi-followup/REPORT_zh.md) |
| `20261204-motion-expansion-5060-r01` | Go2 / 修骨羊 `O=10` 原生长序列扩展（5/5 技术通过，最长 310 帧，质量有限通过） | [报告](20261204-motion-expansion-5060-r01/README.md) |
| `20261204-sheep-dance-5060-r01` | 修脚链羊 11 段纯文本短动作与跳舞实验（技术通过，0/11 舞蹈通过） | [报告](20261204-sheep-dance-5060-r01/REPORT_zh.md) |
| `20261204-sheep-keyframe-inbetween-5060-r01` | 绵羊两关键帧插帧与反事实审计（技术通过，质量不通过） | [报告](20261204-sheep-keyframe-inbetween-5060-r01/REPORT_zh.md) |
| `20261204-sheep-natural-jump-5060-r01` | 绵羊自然跳跃 2/3/5 稀疏关键帧对照（技术通过，模型 0/6 通过） | [报告](20261204-sheep-natural-jump-5060-r01/REPORT_zh.md) |
| `20261204-sheep-observed-velocity-ablation-5060-r01` | 五稀疏帧观察物理速度消融（技术通过，质量不通过） | [报告](20261204-sheep-observed-velocity-ablation-5060-r01/REPORT_zh.md) |
| `20261204-sheep-root-height-5060-r01` | 采样内五锚点 PCHIP 连续根高对照（技术通过，自然单跳 0/2） | [报告](20261204-sheep-root-height-5060-r01/REPORT_zh.md) |
