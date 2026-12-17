# ICAN 科研协作工作区

ICAN 研究如何用实体骨骼代理驱动可编辑的三维角色动画，并检验动作意图（方向、幅度、节奏、接触等）能否跨骨架保留。

**分工约定**：
- **GitHub（本仓库）**：保存代码、实验配置、运行日志、完整中文报告、关键可视化预览图和大文件校验索引（`manifest.json`），用于版本追溯和复现。
- **飞书平台**：维护研究进度、各模块实验总结、任务看板、验收结论和组会决议，方便组员协作查阅。

[飞书科研工作台](https://gcntfe9jqoe9.feishu.cn/docx/CWpRdesdJo0I6ixtFLAcleKKnYf) · [科研知识库](https://gcntfe9jqoe9.feishu.cn/wiki/Atppw5f6bi8X8YkBtoBc3K0dn7b) · [任务与实验多维表格](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf) · [实验总索引](experiments/README.md) · [新成员入门](docs/onboarding.md)

## 当前研究进展（截至 2026-12-11，共 34 项实验）

| 模块 / 方向 | 已完成的实验与核心结论 | 当前未解决的问题 | 入口 |
| --- | --- | --- | --- |
| **DancingBox**（部件捕捉与分段） | 完成官方样例、自录 3 段木偶视频，以及 `video_01` 左臂上下段拆分（r01–r03、全长 186 帧分段与完整双对象重跑）。通过 M40 空状态重建与 M46 校正消除了前期上下臂串段，并消除了整臂 M147/M167 极端跳变。 | 全长 186 帧中，分臂仅 61 帧双段同时有三维观测支撑（M116 后程仍会吞并同色木掌并掉段）；整臂方案有 52 帧无观测且无法直接给出真实肩肘腕关节。 | [模块历史索引](dancingbox/EXPERIMENTS.md) · [全部实验](experiments/README.md) |
| **UniMate**（跨骨架动作生成与插帧） | 完成官方复现、自定义角色、19 模型批量、Alpaca 删骨诊断、Farm 脚链修复、最长 310 帧长序列扩展，以及绵羊跳舞/关键帧补间/观测速度/连续根高消融（共 12 项）。修复脚链消除了极端蒙皮拉伸；连续根高约束消除了末帧骤降。 | 绵羊自然跳跃与舞蹈均未通过动作质量验收（仍有预跳、落地异常或步态滑移）；长序列扩展仍有滑步和局部变速。 | [模块历史索引](unimate/EXPERIMENTS.md) · [全部实验](experiments/README.md) |
| **Box2UniMate_A**（BBox 适配到 UniMate） | 完成 `video_01` 371 帧端到端首跑、保真度误差诊断、长序列拼接对照（余弦/SLERP vs FK 条件滑窗）、分臂输入重跑及前臂映射审计（共 5 项）。精确定位了核心失真机制：外部仅锁腕部 RIC 位置而未锁肩/肘旋转子槽，导致“条件残差接近 0 但导出 FK 腕部严重跑偏（0.56–0.76 BU）”。 | 尚未实跑“同时锁肩肘旋转子槽”的生成消融；起始帧 S0 姿态与实拍下垂姿态存在偏差；纯 FK 条件滑窗接缝跳变仍未达标（0/4 通过）。 | [前臂映射审计](experiments/Box2Unimate_A/20261211-video01-split-forearm-mapping-audit-r01/REPORT_zh.md) · [r01 复盘](docs/Box2Unimate_A_r01_POSTMORTEM_AND_ROADMAP.md) |
| **MoCapAnything V2**（任意骨架单目动捕对照） | 完成本机 RTX 5060 WSL2 CUDA 搭建、Zoo/Obj/Wild/Web/Dance 官方样例全套验证，以及自拍 3 段木偶视频在 `Mannequin22`（22 骨）和 Mixamo `X-Bot`（52 骨）上的全帧推理与 Blender 烘焙（共 8 项）。修正了视频像素倒立、朝向误判和 `static_rot_joints` 关节冻结三个关键工程问题。 | wild 实拍模式无 3D 关节真值（日志 `MPJPE=0.0` 仅占位），动作复现度尚待人工与独立标注评估；操作者手部遮挡时末端仍有高频抖动。 | [X-Bot 三视频报告](experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/REPORT_zh.md) · [全部实验](experiments/README.md) |
| **MoGen 横向对照** | 在同源 `video_01` 完整 MoCap 与同一 52 关节 X-Bot 上，横向对比了 `DancingBox MoGen`、`UniMate` 与确定性 `Fixed IK / Linear IK` 基线。 | 两条未经修正的生成路线均未通过动作质量验收：DancingBox 多余全身运动大且候选方差高；UniMate 受 RIC–FK 分离与硬切跳变影响未优于 Linear IK。现阶段以可审计的确定性 IK 作为工程基线。 | [横向对照报告](experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/REPORT_zh.md) |

## 从这里开始

```bash
git clone https://github.com/Sakiko-Anon/ICAN-Research.git
cd ICAN-Research
python tools/feishu_sync.py --dry-run
```

- **看全貌**：先读 [项目阶段性进展与未来研究规划（2026-12-17）](docs/ICAN_Progress_and_Research_Plan_20261217.md)（通俗梳理项目初衷、34 项实验教训、当前阶段、后续方向与论文思路）。
- **查实验**：看 [实验总索引](experiments/README.md)（含全部 34 项实验的链路状态、质量结论、报告链接和代表性预览图）。
- **跑新实验**：先看 [新实验与复跑规范](experiments/RUN_TEMPLATE.md) 和 [环境、依赖与快速预检](docs/environment.md)，再参考 [阶段规划（2026-12-08，仅计划非成果）](docs/ICAN_Experiment_Plan_20261208.md)。
- **协作与同步**：看 [协作指南](CONTRIBUTING.md)、[飞书同步工具说明](tools/README.md) 和 [AGENTS.md](AGENTS.md)。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| [experiments/](experiments/) | 全部正式实验目录（按模块分文件夹，含报告、命令、配置、日志、脚本、预览图和 `manifest.json`） |
| [dancingbox/](dancingbox/) 与 [unimate/](unimate/) | 早期历史实验索引、技术报告和可共享辅助脚本 |
| [docs/](docs/) | 环境说明、成员入门、阶段复盘（[Box2UniMate_A r01 复盘](docs/Box2Unimate_A_r01_POSTMORTEM_AND_ROADMAP.md)）、实验规划及平台验收文档 |
| [tools/](tools/) | 实验清单检查脚本（`archive_manifest.py`）和飞书多维表格同步工具（`feishu_sync.py`） |

> 大体积二进制产物（模型权重、原视频、完整点云、Blender 工程、动画发布包等）不直接存入 GitHub，保存在本地受控工作区或团队飞书云盘，仓库内通过各实验的 `manifest.json` 记录文件大小、SHA256 和云盘链接。
