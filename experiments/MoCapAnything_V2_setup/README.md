# MoCapAnything_V2_setup · 本地环境搭建与阶段基线

> 状态：`运行受阻`（13:17 CST 按要求暂停） | 模块：`MoCapAnything V2` | 任务 ID：`T-006` | 研究问题：`RQ-006`

## 1. 实验目标

搭建 MoCapAnything V2 本地 WSL2 CUDA 运行环境，下载固定版本官方权重与样例数据并执行首次官方 Zoo GPU 冒烟。

## 2. 实验状态

- 技术链路：`运行受阻`（本机 CUDA 实算、主权重校验与 RMBG-1.4 下载完成；dinov2-large 与完整 2,645 样例未下完，首次 Zoo 冒烟在拉取 RMBG-1.4 时受阻；后续由 `20261205-zoo-smoke-5060-r01` 至 `r05` 接续完成）。
- 动作质量：`not_reviewed`（本阶段尚未产出推理或导出结果，不以 PASS 论）。

## 3. 执行环境

- 主机 / GPU：NVIDIA GeForce RTX 5060 Laptop GPU (8151 MiB, CUDA 12.8)
- WSL2 Ubuntu / Conda `mocapanything_v2` (Python 3.10.22, PyTorch 2.9.0+cu128)
- 上游代码版本：`c99fb22c2f6001958c73c197065322b98ca0b93b`
- 官方主权重：`MoCapAnything_V2/checkpoints/video2pos2rot_epoch60.pt`（SHA256 `f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f`）

## 4. 接续实验目录

- [20261205-zoo-smoke-5060-r01](20261205-zoo-smoke-5060-r01/README.md) · Zoo 单样例 CUDA 推理与 BVH 回读
- [20261205-demo-5060-r02](20261205-demo-5060-r02/README.md) · Zoo 五样例批量推理
- [20261205-full-setup-5060-r03](20261205-full-setup-5060-r03/README.md) · Zoo / Obj / Wild 端到端五栏渲染
- [20261205-local-delivery-5060-r04](20261205-local-delivery-5060-r04/README.md) · 实纹理复核与本机 Gradio Web Demo
- [20261205-dance-5060-r05](20261205-dance-5060-r05/README.md) · Dance Anything 音视频链路复验

## 5. 报告与交付入口

- [搭建报告](delivery/SETUP_REPORT.md) · [失败记录](delivery/FAILURES.md) · [校验清单](delivery/SHA256SUMS.txt) · [环境锁定](delivery/env_lock.txt) · [命令记录](delivery/commands.md)
