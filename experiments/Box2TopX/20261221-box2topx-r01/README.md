# `20261221-box2topx-r01`：TopX 本地部署与 Box2TopX 替换实验

## 实验概述

本实验在本地完整部署 **TopX**（[TopX-OOD-Code](https://github.com/CHDTevior/TopX-OOD-Code), commit `44d00199a7174747520786a0f418cb5a20d4aef5`），审计其 `KTJD-17` 17 维运动表示与 Flow Matching 采样接口，并在统一 X-Bot 52 骨架（保留原始 T-pose Rest Pose）下构建 `Box2TopX` 适配层，对比确定性插值（`B1 SLERP` / `B2 PCHIP`）、`UniMate`（`U1/U2`）与 `TopX`（原生 `T1` + 自定义条件扩展 `T2/T3/T4`）在 60 帧对比、缺失补全与 120–240 帧长序列任务中的真实表现。

## 核心结论速览

1. **接口优势彻底兑现：** TopX `KTJD-17` 无 HML 父子错位，支持原生 240 帧与免统计量归一化；`S01–S08` 编解码回环误差 `<= 1.49e-8 BU / 0.0000°`，全条件锁定 `8/8 PASS`（`seed_diff = 0.00e+00`），原生生成一致性 `|direct - fk|` 仅 `0.0038–0.0076 BU`（相比修复前 UniMate 下降约两个数量级），峰值显存仅 **`645 MB`**。
2. **纯噪声控制仍不敌简单插值：** TopX 在纯噪声硬锁定关键帧（`T3`）下虽大幅领先 UniMate（`G2_20`: `0.274` vs `0.477 BU`），但仍会出现关键帧外跪地坍塌（`jerk95` 高达 `35,212`），证明纯噪声硬替换不适合稀疏运动补全。
3. **PCHIP 初值引导后（`T4`）性能超越 UniMate，在中等缺失上微弱领先 PCHIP：** 留出集 `D3_test`（4 seeds）上，`T4` 在 `G2_20`（`0.1220` vs PCHIP `0.1224 BU`）和 `G3_30`（`0.1470` vs PCHIP `0.1477 BU`）上领先，`seed_sd` 约为 UniMate `R4` 的一半；在 `K3_9` 上仍略逊于 0.00s CPU 成本的 `B2 PCHIP`（`0.0530` vs `0.0514 BU`）。
4. **长序列（115–221 帧）彻底消除 60 帧接缝灾难：** 在 6 段全长 `Simple_Test` 真实视频（M5 IK 代理）上，TopX 单窗口耗时与显存与 60 帧几乎一致（`~10.9s / 645 MB`，240 帧内恒定），`T4` 接缝步长从 UniMate 多窗口拼接的 `0.4244 BU` 降至 **`0.0084–0.0108 BU`**。
5. **工程建议：** 建议将 **PCHIP + TopX `T4`** 作为后续长窗口（≤8 秒）生成修正实验引擎，保留原 UniMate 分支直至多关键帧微调或下游 MoCap 替换验证完成。

## 目录结构与文件索引

- [TASK.md](TASK.md) — 实验任务书登记
- [ENVIRONMENT.md](ENVIRONMENT.md) — `topx` 独立环境、权重 SHA256 与 LLM2Vec 门禁核查
- [INTERFACE_AUDIT.md](INTERFACE_AUDIT.md) — `KTJD-17` 源码与张量流向审计（TopX vs UniMate）
- [REPORT_zh.md](REPORT_zh.md) — 完整中文实验总结报告（逐一回答任务书七项结论问题）
- [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) — 失败案例、旋转误差拆解与限度说明
- [COMMANDS.md](COMMANDS.md) — 完整可复现命令
- [ARTIFACT_MANIFEST.csv](ARTIFACT_MANIFEST.csv) — 全量产物清单与体积统计
- `scripts/` — 适配层（`box2topx_adapter.py`）、验证（`verify_stage3_roundtrip.py`）、各阶段运行与导出脚本
- `runs/` — 官方 Demo（12/12）、`T1` 原生生成、全条件锁定、60 帧与长序列原始 `.npz` 输出
- `animations/` — 可直接在 Blender 编辑的 `.blend` / `.glb` / `.fbx`（均通过 `src_err/glb_err = 1e-6 m` 往返校验）
- `comparisons/plots/` — 对比图表与长序列扩展曲线
- `comparisons/videos/` & `comparisons/contact_sheets/` — X-Bot 52 同步蒙皮视频与联系表
- `metrics/` — 全部阶段 JSON 汇总指标
