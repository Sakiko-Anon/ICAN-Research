# 20261206-camera-3videos-r01 · MoCapAnything V2 三视频对照

> **2026-12-17 归档复核补充**：下方原表为 2026-12-07 00:06 进行中记录（原文保留）。依据本目录后续落盘产物（`manifest.json`、`outputs/compare/SUMMARY.md`、`metrics/attemptA_vs_upright.md`、`logs/codex/rerun_upright_NOTES.md`），本轮已修正首跑输入倒立（旧首跑归档于本地 `archive/attemptA_inverted_input_20261207/`），并完成三段正立视频（371/411/362 帧，30 fps）的完整 CUDA 推理、Blender Cycles 角色烘焙、DancingBox 四路对照与文件哈希校验（`verify_deliverables.py` 四项通过）。wild 模式无 3D 关节真值，动作复现质量仍待人工验收。

- 实验编号：20261206-MAV2-Camera-3Videos-R01
- 负责人：双叶 · Engineer
- 当前状态：运行完成（正立复跑与交付核验通过；动作质量待人工验收）
- 关键报告与预览：[对比总结](outputs/compare/SUMMARY.md) · [倒立 vs 正立指标对照](metrics/attemptA_vs_upright.md) · [OOM 记录](OOM_INCIDENT_video01.md) · [正立复跑记录](logs/codex/rerun_upright_NOTES.md) · [video01 四路预览](logs/codex/upright_4way_video01_qa.png)
- 本机：`D:\Projects\SSH\ican\experiments\MoCapAnything_V2_setup\20261206-camera-3videos-r01\`

## 阶段看板（2026-12-07 00:06 历史快照）

| 阶段 | 状态 | 证据 |
|---|---|---|
| 环境 | PASS | `logs/environment/`，conda `mocapanything_v2`，RTX 5060，权重 SHA 已知 |
| 输入标准化 | PASS | `inputs/normalized/` 371/411/362，1080×1920 |
| 骨架审计 | PASS | `rig/RIG_AUDIT.md`，选用 Box2Unimate 22 关节 Mannequin22 |
| Custom Rig 预处理 | PARTIAL/进行中 | `preprocessing/work/zoo/` 已有 species_info / scale_cache / bvh；渲染与 DINOv2 参考特征进行中 |
| 短序列冒烟 | NOT RUN | 等待预处理完成 |
| 三视频完整推理 | NOT RUN | |
| Blender 角色动画 | NOT RUN | |
| DancingBox 对照 | NOT RUN | |
| 文档/manifest | PARTIAL | TASK.md 已写 |

## 关键硬约束落实

- 主入口：`inference.video2pose2rot` + `video2pos2rot_epoch60.pt`
- 已在实验副本修补 `MAX_SEQ_LEN=512`，默认 `MOCAP_SKIP_CLEAN=1`
- Diff：`patches/video2pose2rot.py.diff`
- 禁止静默截断；完整帧数必须核验
