# TASK — 20261209-video01-arm-split-5090-r01

- 实验编号：20261209-video01-arm-split-5090-r01
- 负责人：双叶 · Engineer（唯一）
- 下达：小此，2026-12-09 14:44 CST；Master 要求先跑通冒烟
- 调度任务书：`/workspace/research-team/tasks/20261209-video01-arm-split-5090-r01.md`
- Master 全文：`/workspace/research-team/tasks/briefs/20261209-video01-arm-split-5090-r01-master-brief.md`

## 本阶段范围

只做首帧标注（A 整臂 / B 左上臂+左前臂）与 SAM2 前 68 MoCap 样本冒烟。

**不做：** 远端 5090、186 全量、CoTracker/X-Bot/MoGen 完整链路、改历史 results_5090 / 源码树。

## 阶段板（冒烟）

| 项 | 状态 |
| --- | --- |
| 目录与文档骨架 | PASS |
| 输入哈希复核（processed / clicks / working_dir.tar.gz） | PASS |
| 提取成功 Pi3 前 68 帧独立副本 | PASS |
| clicks_A / clicks_B | 已核对，沿用候选点击 |
| B 首帧双段叠图检查 | 通过，B_v01，重叠 0 px |
| A/B SAM2 传播 68 样本 EXIT=0 | 两组均完整，B 前臂 16 帧为空，32 帧双段重叠 |
| 关键帧叠图 0/54/88/106/134 | A/B 各 5 张 |
| video_segments 阈值 vs 最大连通域 | A 71/204、B 81/272 对有差异，实际点云均符合最大连通域 |
| 命令/显存/权重记录 | 完成，A 5136 MiB、B 5212 MiB |
| 原始点击结束哈希 | 与指定 SHA256 一致 |
| 冒烟结果 | PARTIAL，正式验收待团队复核 |

## 约束摘要

Codex 主实现；agy 交叉核验。禁止 forbidden flags。证据交小此，不自验收，不开 5090。
