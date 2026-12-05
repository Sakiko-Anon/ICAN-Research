# 20261204-farm-rig-5060-r01 · Farm Animal Pack 脚链拓扑修复与蒙皮核验

> 状态：`运行完成` | 模块：`UniMate`

## 1. 实验目标

诊断并修复 Farm Animal Pack（Cow、Pig、Sheep）中四足 `Foot` 挂在 `root` 导致的蒙皮极度拉伸与小腿叶节点旋转丢失问题，构建 `SheepChain` 派生资产，并对“原拓扑/修脚链 × 自由/连续根轨迹” 8 格矩阵及 `finish` 候选进行 Blender 重导入逐帧求值蒙皮量化核验。

## 2. 实验状态

- 技术链路：`运行完成`（`kimi-followup/verification.json` 全部 PASS：6 个预览源、8 格因子矩阵、360 行逐帧蒙皮指标及三栏对比 MP4 完整解码通过）。
- 动作质量 / 验收边界：修脚链将 Sheep 最差帧 p99 边长比从 `6.6–12.5` 降至 `1.43–1.51`；首选展示候选 **Sheep finish seed 42** 具连续 19 帧（20–38 帧）四蹄腾空与末段站立，但仍有 0.77% 身高过渡穿地且包含外部根轨迹与末段后处理，不能作为纯文本自然跳跃证明。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu-22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：Conda `unimate`、PyTorch 2.8.0+cu128、Blender 4.0.2（空场景重导入 ARMATURE 求值）
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`）

## 4. 实验流程

1. 构建 `Foot -> LowLeg` 派生资产 `inputs/Cow/`、`inputs/SheepChain/`（`scripts/build_chain.py`，保持静息世界坐标与网格不变）。
2. 运行 Cow 步行、Pig 转向与 Sheep 跳跃对照采样及连续根轨迹引导（`scripts/sample.sh`、`scripts/roottrack.sh`、`scripts/chaintrack.sh`、`scripts/finish_poses.sh`）。
3. 在 Blender 4.0.2 空场景重导入全部 8 格因子矩阵与 `finish` GLB，提取 60×1258×3 求值蒙皮顶点（`kimi-followup/scripts/audit_skins.py`、`audit_factorial.py`）。
4. 渲染统一正交相机三栏对比视频与关键帧拼图并执行完整性校验（`render_comparisons.py`、`verify_artifacts.py`）。

## 5. 阶段结果

| 单元 / 阶段 | 四蹄腾空帧 | 最差帧 p99 边长比 | 最大穿地 | 证据 |
|---|---|---:|---:|---|
| 原拓扑 + 自由根 (seed 42) | 41–59（不落回） | 12.543 | 0.0505 | [`kimi-followup/sheep_matrix.json`](kimi-followup/sheep_matrix.json) |
| 修脚链 + 自由根 (seed 42) | 4–6 | 1.511 | 0.0387 | [`kimi-followup/factorial_metrics.json`](kimi-followup/factorial_metrics.json) |
| 修脚链 + 连续根 (seed 42) | 0–16, 20–38 | 1.495 | 0.0112 | [`kimi-followup/factorial_metrics.json`](kimi-followup/factorial_metrics.json) |
| **finish 候选 (seed 42)** | **20–38（19 帧）** | **1.427** | **0.0087** | [`kimi-followup/metrics.json`](kimi-followup/metrics.json) |
| finish 备选 (seed 43) | 20–38（19 帧） | 1.350 | 0.0370 | [`kimi-followup/per_frame_metrics.csv`](kimi-followup/per_frame_metrics.csv) |

## 6. 最终产物

- 量化指标与核验：[`kimi-followup/metrics.json`](kimi-followup/metrics.json) · [`kimi-followup/per_frame_metrics.csv`](kimi-followup/per_frame_metrics.csv) · [`kimi-followup/sheep_matrix.json`](kimi-followup/sheep_matrix.json) · [`kimi-followup/verification.json`](kimi-followup/verification.json)
- 飞书云盘大文件档案：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/XzE0fxtnhlCoOPdYeQsc2zXmneb)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-farm-rig-5060-r01_binaries_all_part01.zip` | 13.13 MB (13,772,726 B) | `1367f2f4451435c7be161bf36da48263de41f3ce800cb4590a4036226c15520f` | [下载](https://gcntfe9jqoe9.feishu.cn/file/TpSgbYJMIoeDdMxMuAwc0Fumnbf) |
| `20261204-farm-rig-5060-r01_binaries_all_part02.zip` | 4.26 MB (4,461,952 B) | `98e7f1a470db81f4a26810f62d8306df96f7fc31e11e40a0faebad608cdaf59c` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VuRabcBoBoAI2VxbHggcbblknsc) |
| `Sheep-jump_up_finish_42.glb` | 127.4 KB (130,448 B) | `8c926eb22dcaefd4de72c1ff05ee9652ee8b2f1f4b2f99ad5526b794ff56ed74` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Ln9wb3ZmBoOVPxxhvZ9cmnNpnye) |
| `Sheep-jump_up_finish_43.glb` | 127.4 KB (130,448 B) | `682f62812f4c074876dedfdcb7c8af01703c832bba8421888f580db16abc97e8` | [下载](https://gcntfe9jqoe9.feishu.cn/file/WRU0b4vI3ozSdAxQ3xucDedKnMg) |
| `Sheep_old_chaintrack_finish_42.mp4` | 213.1 KB (218,178 B) | `d1da0e8c1c21efbe388f4b8a4bc71c709726e1e9fd31452a9606982037242295` | [下载](https://gcntfe9jqoe9.feishu.cn/file/AL4sbDzmyoqyiNx2qXAc8BBinwb) |
| `Sheep_old_chaintrack_finish_43.mp4` | 235.7 KB (241,339 B) | `bd60da9ec5fbf7f3ab63f92f5bd2dc7b2a1e54068291b37986e19eb03557a78d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Hm6SbEWVqoACYAxVSZwcUKtwnWh) |

## 7. 预览链接

### Sheep 三栏对比关键帧（旧拓扑自由根 / 修脚链+连续根 / finish，seed 42）
![Sheep_old_chaintrack_finish_42](kimi-followup/media/Sheep_old_chaintrack_finish_42_keyframes.jpg)

### Cow 修脚链步行对照关键帧（seed 42）
![Cow_walk_42](outputs/comparisons/Cow_walk_42_keyframes.jpg)

## 8. 实验报告及复现入口

- [收尾核验完整报告](kimi-followup/REPORT_zh.md) · [标准报告入口](REPORT_zh.md) · [预注册计划](PLAN.md)
- [复现命令](COMMANDS.md) · [实验档案清单](manifest.json)
