# 任务登记：`20261220-unimate-condition-validation-r01`

- **实验编号**：`20261220-unimate-condition-validation-r01`
- **工作区**：`D:\Projects\SSH\ican`（WSL2: `/mnt/d/Projects/SSH/ican`）
- **运行环境**：NVIDIA GeForce RTX 5060 Laptop GPU (8 GB)、WSL2 Ubuntu 22.04、Conda `unimate`、Blender 4.0.2
- **目标骨架**：Mixamo X-Bot 52 关节（保留原始 T-pose Rest Pose）
- **模型权重**：`unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt`（SHA256: `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`）
- **参考实验**：`experiments/mogen_comparison/20261220-simple-motion-comparison-r01/`
- **产物目录**：`experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/`
- **随机种子**：`42`, `43`（`A0–A5` 采用 paired noise / 共同随机数，且已验证单样本与官方 `generate_samples` 误差 `0.000e+00`）
- **时间轴**：30 FPS，`f60` 单窗口（60 个特征帧对应 61 个输入姿态帧）

## 核心验证问题

1. 我们是否正确理解并实现了 UniMate 的运动表示？
2. 当前 `Box2UniMate_A` 的编码、条件掩码和解码流程是否正确？
3. UniMate 能否准确保留指定的关节旋转？
4. 同时约束位置和旋转，能否解决最终姿态偏差（Dense `win60` FK RMS 从 `0.3267–0.3688 BU` 降至 `0.05 BU` 以内）？
5. 在获取相同关键帧信息时，UniMate 与普通插值（`M6` SLERP、`M7` PCHIP）相比表现如何？

## 实验阶段

- **阶段一**：源码与数据接口检查 → `INTERFACE_AUDIT.md`
- **阶段二**：建立数字标准答案 `S01–S08`（并索引上一轮 6 段真实 `win60` 数据）
- **阶段三**：`U0` 编码/解码回环、`U1` 全锁定、`U2` 官方接口对照（`--inbetween` 与 `--motion_edit`）
- **阶段四**：运动约束消融 `A0–A5` × (`dense`, `sparse`) × (`s42`, `s43`)（先冒烟 `S02/S03/S04`，再扩展至全部 14 段）
- **阶段五**：与 `M5`/`M6`/`M7` 公平对比（拆分关键帧与非关键帧）
- **阶段六**：Blender `.blend`/`.glb`/`.fbx` 导出校验、诊断曲线与同步对比视频
- **阶段七**：文档、`ARTIFACT_MANIFEST.csv`、`experiments/README.md` 索引更新
