# ICAN 科研协作工作区

ICAN 研究如何用实体骨骼代理驱动可编辑的三维角色动画，并评估快慢、幅度、接触等动作意图能否跨骨架保留。研究路线从连续视频或显式关键姿态提取运动条件，经过部件几何、功能链映射和目标骨架约束，再进行动作生成、导出与评价。项目问题、分工和研究验收在飞书维护，代码、版本与实验依据在这里归档。

[飞书科研工作台](https://gcntfe9jqoe9.feishu.cn/docx/CWpRdesdJo0I6ixtFLAcleKKnYf) · [科研知识库](https://gcntfe9jqoe9.feishu.cn/wiki/Atppw5f6bi8X8YkBtoBc3K0dn7b) · [任务与实验](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf) · [新成员入门](docs/onboarding.md)

## 研究模块与阶段证据

| 模块 | 分工与已有记录 |
| --- | --- |
| [DancingBox](dancingbox/EXPERIMENTS.md) | 单目部件 BBox 与 BBox 条件动作生成。已有官方样例和自录三段对照，独立参考和异常跳变仍待复核。 |
| [UniMate](unimate/EXPERIMENTS.md) | 骨架预处理、动作补间及长序列扩展。已归档官方样例、农场资产、绵羊根高对照与长序列扩展。扩展实验最长 310 帧并完成 Blender 回读，仍观察到滑步和局部变速。 |
| [Box2UniMate_A](experiments/Box2Unimate_A/20261204-video01-5060-r01/reports/FINAL_REPORT.md) | 将 BBox 几何适配成 UniMate 条件。已有一条 371 帧长序列的 Dense、Sparse 与 Linear 对照。正式导出的固定骨长轨存在腕部代理误差，仍需独立腕肘基准。 |
| [MoCapAnything V2](experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/REPORT_zh.md) | 任意骨架动捕对照。本机 CUDA 已跑通 Zoo、Obj 和 Wild 样例。Jaguar BVH 已在 Blender 回读，五栏预览恢复官方纹理。 |

## 从这里开始

```bash
git clone https://github.com/Sakiko-Anon/ICAN-Research.git
cd ICAN-Research
python tools/feishu_sync.py --dry-run
```

- [环境、依赖与快速预检](docs/environment.md)给出上游固定版本、安装入口和实验所需资料。仓库里的同步工具和本地预览只需要 Python 3.10+、Git，连接飞书时再准备 Lark CLI 与个人授权。
- [实验总览](experiments/README.md)、[现有复跑规范](experiments/RUN_TEMPLATE.md)和[历史复跑入口](experiments/migration-20261203/README.md)提供实验 ID、报告、参数和产物位置。复跑前核对历史命令的绝对路径和输出目标。
- [协作指南](CONTRIBUTING.md)说明 Git 提交、飞书同步和组会流程。[AGENTS.md](AGENTS.md)供 Coding Agent 使用。
- [平台搭建与验收](docs/platform-acceptance.md)与[完整实验档案验收](docs/archive-acceptance.md)记录实际验证和成员邀请事项。

## 目录

| 路径 | 内容 |
| --- | --- |
| [experiments/](experiments/) | 现有实验目录、配置、命令、证据、脚本和复跑入口 |
| [dancingbox/](dancingbox/) 与 [unimate/](unimate/) | 模块索引、历史技术档案和可共享的辅助代码。既有本机第三方代码路径见环境文档。 |
| [tools/](tools/) | 手动飞书同步 |
| [docs/](docs/) | 环境、成员入门和平台验收 |

原始工作区的申报书、购买或下载的素材、模型权重、离线环境、原视频及整套动画发布包通过组内受控位置获取。实验档案中的源路径和校验值用于定位和核对，部分历史路径在完整工作区中才存在。
