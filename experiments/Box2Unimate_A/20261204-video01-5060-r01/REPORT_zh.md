# Box2Unimate_A r01 完整实验报告（入口）

> 本轮原始分阶段报告完整保留在 [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) 及 `reports/M0_REPORT.md`–`reports/M7_REPORT.md`；失败记录见 [`FAILURES.md`](FAILURES.md)。以下摘录原报告核心结论，不改动任何历史陈述。

## 核心结论（源自 `reports/FINAL_REPORT.md`）

- **技术链路**：M0–M8 全部运行完成并通过本地校验（`logs/m8_status.json`）。5 条序列（Linear + Dense 42/43 + Sparse 42/43，60 帧窗口、15 帧重叠、8 窗口共 32 次官方采样）均覆盖 370 特征帧 / 371 姿势，4 个 GLB 与 2 个 FBX 完成 Blender 回读校验，同步生成 371 帧四栏对照视频 `outputs/animated/Box2Unimate_A_comparison.mp4`。
- **量化与边界**：加权轨迹与固定骨长 FK 在目标保持和骨长约束之间存在取舍（固定骨长 FK 相对 371 帧预裁剪腕代理，Linear 最大误差 `0.23417`，UniMate `0.28124–0.60216`；加权 Dense 腕最大误差 `0.05150` 低于 Linear `0.12209`，加权 Sparse `0.15158–0.30137` 高于 Linear）。腕目标是左臂框中心代理、肘由二骨 IK 推断，原始观测不足以给生成关节作绝对准确度排名，整体实验等待评审验收。

完整章节、数据表与分析请直接阅读：[reports/FINAL_REPORT.md](reports/FINAL_REPORT.md)。
