
# UniMate 长序列连续生成与窗口拼接

实验 **20261210-video01-unimate-stitch-r01** 使用上一轮的 X-Bot 52 骨架、种子与外部观测。四组离线融合、四组真实条件滑窗以及两种两窗口冒烟均已落盘。

- **执行 PASS**。八条新动画均为 371 帧、30 FPS，GLB 和 FBX 逐帧回读及拓扑核验通过。
- **连续性 PARTIAL**。融合 2/4 达到冻结标准，纯条件式滑窗 0/4。相邻窗重叠保持与新帧跨界连续性分别验收。
- **运动控制保持 PASS**。两种方法有效观测腕代理 RMS 均符合 5% 相对门槛。原始 RIC 的硬约束可在特征中精确保持，固定骨长 FK 腕部仍有约 0.75 BU 量级的代理误差。

[正式中文报告](REPORT_zh.md) · [验收冻结](TASK.md) · [复现入口](COMMANDS.md) · [基线审计](BASELINE_AUDIT.md) · [失败与重试](FAILURE_ANALYSIS.md) · [指标 CSV](comparison/metrics.csv) · [归档清单](manifest.json)

| 组 | 四栏同步视频 | 七处接缝慢放 | 轨迹与速度 |
| --- | --- | --- | --- |
| Dense-42 | [视频](comparison/videos/dense_42_four_way.mp4) | [慢放](comparison/videos/dense_42_seven_seams_slow.mp4) | [曲线](comparison/trajectories/dense_42_trajectory_and_motion.png) |
| Dense-43 | [视频](comparison/videos/dense_43_four_way.mp4) | [慢放](comparison/videos/dense_43_seven_seams_slow.mp4) | [曲线](comparison/trajectories/dense_43_trajectory_and_motion.png) |
| Sparse-42 | [视频](comparison/videos/sparse_42_four_way.mp4) | [慢放](comparison/videos/sparse_42_seven_seams_slow.mp4) | [曲线](comparison/trajectories/sparse_42_trajectory_and_motion.png) |
| Sparse-43 | [视频](comparison/videos/sparse_43_four_way.mp4) | [慢放](comparison/videos/sparse_43_seven_seams_slow.mp4) | [曲线](comparison/trajectories/sparse_43_trajectory_and_motion.png) |

[窗口布局](scripts/layout.py) 和 [官方运动学拼接模块](scripts/window_stitch.py) 提供索引、末帧恢复、绝对坐标和余弦/SLERP 融合，以及历史优先级张量合成。[模型入口](scripts/conditioned.py) 使用原 Box2UniMate 条件、官方 checkpoint 与 generate_samples In-Betweening。[离线入口](scripts/offline.py) 读取原始窗口并防止输出组重复写入。

自带外部条件的 [可复用命令入口](scripts/external.py) 使用任意长度的归一化特征及布尔掩膜。105 特征帧的两窗实测生成 106 姿态，两窗完整采样张量与 Dense-42 冒烟逐元素一致。 [复核](audit/reusable_entry.json)。
