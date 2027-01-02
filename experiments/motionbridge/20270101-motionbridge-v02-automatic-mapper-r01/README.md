# MotionBridge v0.2 自动映射

执行日期 2027-01-01。工程核心、受控映射、模型与导出通过。**完整任务 PARTIAL**，未取得实拍鸟形代理和独立人工复核。

[报告](REPORT_zh.md) · [任务书](TASK.md) · [复现](COMMANDS.md) · [问题与补拍](FAILURE_ANALYSIS.md) · [汇总](metrics/mapping_summary.json) · [模块文档](../../../docs/motionbridge/AUTOMATIC_MAPPING.md)

主评匿名合成留出 12 个配对。100 条边与 40 条功能链全部符合预设参考。真实人形动作回归 9/9，鸟翼与四足只使用数字方向驱动真实骨架。4 组 Blender 导出均有 GLB 数值回读与 FBX 层级检查。

| 查看内容 | 路径 |
|---|---|
| 自动对应 | [人形](previews/historic.svg) · [鸟翼](previews/avian.svg) · [四足](previews/quadruped.svg) |
| 留空示例 | [重复候选](previews/duplicate.svg) · [间隔段](previews/gapped.svg) |
| 同条件后端 | [方向和位置残差](metrics/backend_smoke.csv) · [FK 重算](metrics/fk_checks.csv) |
| 可编辑动画 | 本地 outputs 下的 bird_deterministic、bird_topx02、quadruped 和 humanoid，各有 animation.blend、animation.glb、animation.fbx |
| 候选与条件 | runs 各案例的 prep 目录中保留 mapping、mapping_audit、candidates、observation、condition 和 initial_pose |

![数字双翼驱动 Bird Rig，TopX 第 20 帧](outputs/bird_topx02/preview_f020.png)
