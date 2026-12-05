# 00_SUMMARY — 实验总结

**执行日期**：2026-11-21 ｜ **执行环境**：AutoDL 云服务器，RTX 5090 32GB（驱动 595.71.05）｜ **仓库**：UniMate @ `b78c7807df7cf4231d4e67f8d0ece29c5e11025b`

## 结论：复现成功 ✅

UniMate 官方预训练模型 `unimate_uniml3d_f60_v3` 在 RTX 5090 上完成全部 P0/P1 实验：
三个官方非人形骨架（Eagle 51 关节 / Unitree Go2 18 关节 / Shark 16 关节）的文本驱动动画
**推理 → 骨骼运动生成 → 带 Mesh 的 GLB/FBX 导出** 全链路成功，且经独立脚本验证
（非静止 motion、mp4 可解码、GLB 含真实 animation 数据）。

## 实验结果矩阵

| 实验 | 状态 | 关键结果 |
|---|---|---|
| E1 环境检查（阶段一） | **SUCCESS** | torch 2.8.0+cu128 识别 sm_120，4096² matmul + Conv2d 实测通过 |
| M1 模型下载验证（阶段二） | **SUCCESS** | checkpoint_step_150000.pt（1.19GB，443 张量）加载成功 |
| T1 Eagle（阶段三） | **SUCCESS** | 3/3 rep，验证 13/13 OK（motion/mp4/GLB/FBX） |
| T2 Unitree Go2（阶段三） | **SUCCESS** | 3/3 rep，13/13 OK |
| T3 Shark（阶段三） | **SUCCESS** | 3/3 rep，13/13 OK |
| T4 Cross-Skeleton（阶段四） | **SUCCESS** | 3 骨架 × "An object turns around." × 3 rep，各 13/13 OK |
| T5 自定义骨架预处理（阶段五） | **SUCCESS（有保留）** | rig_preprocess（rule 标注）端到端产出 cond.npy + canonical GLB；用示例资产验证，**不等同未见骨架测试** |
| T6 Motion In-Betweening（阶段六） | **NOT EXECUTED** | 无真实 motion clip 数据源，不伪造；接口已完成源码级分析（见 06 报告） |

## 关键性能数据（实测）

| 指标 | 数值 |
|---|---|
| 单条 60 帧 motion 采样耗时 | 4.2–5.6 s（batch=1，cfg_scale=3.0） |
| 模型+T5 加载耗时 | 约 40 s（T5 已缓存后） |
| 采样峰值显存 | **1148 MiB**（32GB 卡的 3.5%，余量极大） |
| 单条动画导出耗时 | 约 65 s（Blender 4.0.2 headless，含 GLB+FBX） |

## 生成质量（自动验证 + 初步观察）

- 全部 21 条 motion（7 组实验 × 3 rep）：形状 (60, J, 12)，数值有限，时间维度非静止；
- 全部 GLB：glTF 2.0 合法，含 1 个 animation、96–102 个 channels、mesh+skin 齐全；
- FK 预览 mp4 全部可解码；
- 跨骨架实验同一 checkpoint 无修改直接处理 51/18/16 关节三种拓扑，无架构不兼容错误；
- 深度人工质量审查（姿态语义与文本符合度、穿模等）以回拉的 mp4/GLB 为准，见 `03_EXPERIMENTS.md`。

## 最重要的技术限制

1. 60 帧（2 秒）生成窗口；长动作需 expansion 链式拼接；
2. 关节预算 70（+1 增广槽位）；仅生成旋转 + root 轨迹；
3. 权重 CC BY-NC 4.0（非商业）；
4. 国内网络需镜像组合：pip 腾讯/清华 + HF hf-mirror + git githubfast + Blender 清华镜像；
5. Windows 工作机克隆的仓库需转 LF 才能在 Linux 执行（本工程已全部处理并记录）。

## 产物入口

`artifacts/{eagle,unitree_go2,shark,cross_skeleton/{eagle,unitree_go2,shark},custom_rig/shark_repro}/`，
清单见 `ARTIFACT_MANIFEST.csv`，逐项设计见 `reports/03_EXPERIMENTS.md`。
