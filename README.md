# ICAN 科研协作工作区

ICAN 研究如何用实体骨骼代理驱动可编辑的三维角色动画，并检验动作意图（方向、幅度、节奏、接触等）能否跨骨架保留。

**分工约定**：
- **GitHub（本仓库）**：保存代码、实验配置、运行日志、完整中文报告、关键可视化预览图和大文件校验索引（`manifest.json`），用于版本追溯和复现。
- **飞书平台**：维护研究进度、各模块实验总结、任务看板、验收结论和组会决议，方便组员协作查阅。

[飞书科研工作台](https://gcntfe9jqoe9.feishu.cn/docx/CWpRdesdJo0I6ixtFLAcleKKnYf) · [科研知识库](https://gcntfe9jqoe9.feishu.cn/wiki/Atppw5f6bi8X8YkBtoBc3K0dn7b) · [任务与实验多维表格](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf?table=tblRNN5L0v7cYfqD) · [飞书云盘总目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/CyfZfN87xlJ8rXdS7oBcwJoYnUf) · [实验总索引](experiments/README.md) · [新成员入门](docs/onboarding.md)

## 当前研究进展（截至 2026-12-26，共 43 项实验）

统计口径：**34 个正式 `YYYYMMDD-*` 实验目录 + 1 个搭建基线 + 8 组早期历史档案 = 43 项实验**（逐条链路状态、研究结论、报告及云盘链接见 [实验总索引](experiments/README.md)）。

| 模块 / 方向 | 实验数 | 已完成的实验与核心结论 | 当前未解决的问题 | 入口 |
| --- | ---: | --- | --- | --- |
| **DancingBox**（部件捕捉与分段） | 8（5 正式 + 3 历史） | 完成官方样例、自录 3 段木偶视频，以及 `video_01` 左臂上下段拆分（r01–r03、全长 186 帧分段与双对象重跑）。通过 M40 空状态重建与 M46 校正消除前期上下臂串段及 M147/M167 极端跳变。 | 全长 186 帧中分臂仅 61 帧双段同时有三维观测支撑（M116 后程吞并同色木掌并掉段）；整臂方案有 52 帧无观测且无法直接给出真实肩肘腕。 | [模块历史索引](dancingbox/EXPERIMENTS.md) · [全部实验](experiments/README.md#1-dancingbox左臂上下段拆分遮挡恢复与全长-mocap5-轮) |
| **UniMate**（跨骨架动作生成与插帧） | 12（7 正式 + 5 历史） | 完成官方复现、自定义角色、19 模型批量、Alpaca 删骨诊断、Farm 脚链修复、最长 310 帧扩展及绵羊跳舞/关键帧/速度/连续根高消融。修脚链消除了极端蒙皮拉伸；连续根高消融消除了末帧骤降。 | 绵羊自然跳跃与舞蹈均未通过动作质量验收；长序列扩展仍有滑步和局部变速。 | [模块历史索引](unimate/EXPERIMENTS.md) · [新实验目录](experiments/unimate/README.md) |
| **Box2UniMate_A**（BBox 适配、控制修复与插值引导修正） | 7 | 完成首跑、误差诊断、拼接对照、分臂输入、前臂映射审计，并在 `20261220` 与 `20261221` 轮中修复 HML 父子旋转槽位锁定（`A5 Dense` 全身 `FK/gap/inact = 0.0000 BU`），实现 `ICPlan` Flow Matching 插值引导修正（留出集 `R4_pchip_t075` 较纯噪声 `R2` 降误 **3×–7.5×**，`G3_30` 上 `R5` 略优 `PCHIP`）。 | 稀疏纯噪声采样仍现锯齿（`jerk95≈20,000`）；`HML-12` 存在父子旋转槽冗余副本与 `61→60` 帧差，且不含肢体方向通道；短缺口仍以 `PCHIP` 最稳。 | [条件验证](experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/REPORT_zh.md) · [运动修正](experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/REPORT_zh.md) · [r01 复盘](docs/Box2Unimate_A_r01_POSTMORTEM_AND_ROADMAP.md) |
| **Box2TopX**（TopX 部署、官方 LLM2Vec 复现与位置/旋转解耦验证） | 4 | 完成 `TopX-OOD-Code` 本地部署与 `KTJD-17` 审计（`<=1.49e-8 BU`，240 帧显存 `645 MB`）、Mistral-7B 替换负结果排查、官方 **`LLM2Vec-Meta-Llama-3-8B-Instruct`** 复现（`bf16_cpu cos=0.99996`, `nf4_gpu cos=0.982–0.985`；`T3` 补全 18/18 降误 `-9.8%–-25.5%`），以及位置/旋转控制接口独立验证（证实 `C2` 仅位置 `100%` Direct–FK 脱耦与 `C3_root` 镜像漂移；留出集 `test` 上 `T4_TopX_Guided` 在 `C4` `-30.6%`、`C5` `-19.0%`、`K3_9/G2_20 C5` `-12.5%/-13.9%` 与 `C6` 去噪 `-18.2%` / 抖动降 `9.7×` 胜出确定性基线）。 | `C2` 纯位置无旋转不可直接用于 `T3`；`C3` 仅靠旋转预测根平移在留出集不稳定（`+47.5%`）；前臂/手腕轴向扭转在几何上不可由位置/方向唯一辨识；误将 BBox 中心当关节致 `47.80°` 误差；X-Bot 单臂纯文本仍偏置右臂。 | [部署说明](topx/README.md) · [语义编码 (Llama-3)](experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/REPORT_zh.md) · [位置/旋转验证](experiments/Box2TopX/20261222-topx-position-rotation-control-r01/REPORT_zh.md) |
| **MoCapAnything V2**（任意骨架单目动捕对照） | 8（1 基线 + 7 正式） | 完成 WSL2 CUDA 搭建、Zoo/Obj/Wild/Web/Dance 官方样例验证，以及自拍 3 段木偶视频在 `Mannequin22`（22 骨）和 `X-Bot`（52 骨）上的全帧推理与烘焙，修复像素倒立、朝向误判和关节冻结三个工程问题。 | wild 实拍模式无 3D 关节真值（日志 `MPJPE=0.0` 仅占位），手部遮挡时末端仍有高频抖动。 | [搭建基线](experiments/MoCapAnything_V2_setup/README.md) · [X-Bot 三视频报告](experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/REPORT_zh.md) |
| **MoGen 横向对照**（同源 MoCap 横评） | 2 | 完成 `video_01` 长序列及 `Simple_Test` 6 段低遮挡短视频 × 7 种方法（M1–M7）在统一 52 关节 X-Bot 上的完整横评（修复 Pi3 等比例 `672×378` 与分段分离，6/6 视频 100% 3D 覆盖）。 | `Simple_Test` 中 `M5/M6/M7` 确定性基线准确复现全部 6 动作（非目标肢体误动 `0.000`）；未经修复的生成式路线仍受脱耦、接缝跳变、蹲姿归一化或高频抖动影响。 | [video_01 横评](experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/REPORT_zh.md) · [Simple_Test 六段横评](experiments/mogen_comparison/20261220-simple-motion-comparison-r01/REPORT_zh.md) |
| **mocap_ground_truth**（独立真值评测与盲标） | 1（+ 跨轮计划） | 完成独立评测协议、候选帧表与 `Simple_Test` 6 段横屏片 **A0 双人盲标试标技术准备**（离线标注工具、原图去元数据打包、哈希核验与合成数据门禁测试）。 | 真人双盲试标尚未执行，尚无二维人工参考、相机配准或独立三维真值评分。 | [总计划](experiments/mocap_ground_truth/README.md) · [A0 试标准备报告](experiments/mocap_ground_truth/20261222-simple-a0-cpu-r01/REPORT_zh.md) |
| **MotionBridge**（公共运动中间层 v0.1） | 1 | 抽取统一数据契约、通用运动学与三后端（确定性 / UniMate / TopX）CLI 调度与 Blender 导出回读；CPU 单测 20/20、历史确定性回归 9/9、三后端同源实跑与回读 3/3 全部通过。 | 仅完成显式配置映射与工程链路重构，自动拓扑映射、非人形实拍闭环与置信度自适应留待 v0.2。 | [模块文档](docs/motionbridge/README.md) · [v0.1 验收报告](experiments/motionbridge/20261226-motionbridge-v01-r01/REPORT_zh.md) |

## 从这里开始

```bash
git clone https://github.com/Sakiko-Anon/ICAN-Research.git
cd ICAN-Research
python tools/feishu_sync.py --dry-run
```

- **查实验（最全入口）**：看 [实验总索引](experiments/README.md)（全部 **43 项**实验的链路状态、质量结论、报告、云盘链接与预览图）。
- **看阶段全貌**：读 [项目阶段性进展与未来研究规划（2026-12-17）](docs/ICAN_Progress_and_Research_Plan_20261217.md)（注：反映截至 2026-12-17 的 34 项实验；12-20 至 12-26 新增的 9 项实验见 [实验总索引](experiments/README.md)）。
- **跑新实验**：先看 [新实验与复跑规范](experiments/RUN_TEMPLATE.md) 和 [环境、依赖与快速预检](docs/environment.md)，再参考 [2026-12-08 实验统筹计划（仅计划非成果）](docs/ICAN_Experiment_Plan_20261208.md)。
- **协作与同步**：看 [协作指南](CONTRIBUTING.md)、[飞书同步工具说明](tools/README.md) 和 [AGENTS.md](AGENTS.md)。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| [motionbridge/](motionbridge/) 与 [configs/motionbridge/](configs/motionbridge/) | 公共运动数据契约、通用运动学、三后端适配器、Blender 导出桥接、配置示例与 [CPU 单测](tests/motionbridge/) |
| [experiments/](experiments/) | 全部正式实验目录（按模块分文件夹：`dancingbox`、`Box2Unimate_A`、`Box2TopX`、`mogen_comparison`、`MoCapAnything_V2_setup`、`unimate`、`mocap_ground_truth`、`motionbridge`） |
| [topx/](topx/README.md) | TopX 本地部署说明与环境配置（源码、权重与大型缓存 `.gitignore` 隔离） |
| [dancingbox/](dancingbox/EXPERIMENTS.md) 与 [unimate/](unimate/EXPERIMENTS.md) | 早期历史实验索引、技术报告和可共享辅助脚本 |
| [docs/](docs/) | 环境说明、成员入门、阶段复盘（[Box2UniMate_A r01 复盘](docs/Box2Unimate_A_r01_POSTMORTEM_AND_ROADMAP.md)）、研究规划及平台验收文档 |
| [tools/](tools/README.md) | 实验清单检查脚本（`archive_manifest.py`）和飞书多维表格同步工具（`feishu_sync.py`） |

> 大体积二进制产物（模型权重、原视频、完整点云、Blender 工程、动画发布包等）不直接存入 GitHub，保存在本地受控工作区或团队飞书云盘，仓库内通过各实验的 `manifest.json` 记录文件大小、SHA256 和云盘链接。
