# 实验任务书登记：`20261221-unimate-motion-refinement-r01`

- **实验编号**：`20261221-unimate-motion-refinement-r01`
- **工作区**：`D:\Projects\SSH\ican`
- **目标骨架**：Mixamo X-Bot 52 关节（保留原始 T-pose Rest Pose）
- **运行环境**：RTX 5060 Laptop 8 GB、WSL2 Ubuntu 22.04、`unimate` / `s2motion` / Blender 4.0.2
- **模型权重**：`unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt`（不修改权重）
- **参考实验**：`experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/`
- **产物目录**：`experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/`
- **统一时间轴**：`f60` 单窗口、30 FPS（61 个姿态帧编码为 60 个特征帧，不变速）

## 数据集划分

- **D1**：上一轮 8 段数字标准动作（`S01–S08`），精确误差验证
- **D2**：上一轮 6 段真实视频 `win60` `M5 Direct IK` 代理动作（非物理动捕真值）
- **D3**：12 段独立于 UniMate 的复杂自然全身动作（DancingBox HumanML3D 扩散纯文本生成，20 Hz 物理时间重采样至 30 FPS 并映射到 X-Bot 52；严禁用于冒充光学动捕真值）
  - 开发集（`dev`，6 段）：`N01_walk`、`N02_squat`、`N03_jump`、`N04_wave`、`N05_turn`、`N06_arm_swing_step`
  - 留出测试集（`test`，6 段，冻结参数后评估）：`N07_run`、`N08_walk_turn`、`N09_squat_hold`、`N10_jump_forward`、`N11_wave_left`、`N12_punch_kick`

## 三组核心实验

1. **实验一（关键帧密度）**：`K1=30, K2=15, K3=9 (stride-8), K4=4, K5=2`，对比 `B1` SLERP、`B2` PCHIP、`B3` UniMate 官方 `--inbetween`、`B4` 修复后 `Box2UniMate_A Sparse`（全姿态 HML 掩码）。
2. **实验二（连续缺失）**：`G1=10 (0.33s), G2=20 (0.67s), G3=30 (1.00s), G4=45 (1.50s)` 帧，先做全身时间缺失，再做单臂/单腿局部缺失。
3. **实验三（插值引导 Flow Matching 修正）**：`R0` SLERP、`R1` PCHIP、`R2` 纯噪声 UniMate、`R3` SLERP+Reflow、`R4` PCHIP+Reflow、`R5` 最佳修正方案+运动学一致性校正（单独保存原始输出与校正结果）。开发集消融 `t_start ∈ {0.75 (低), 0.50 (中), 0.25 (高)}`，冻结最优设置后在留出集上使用 4 个种子（`42, 43, 44, 45`）验证。
