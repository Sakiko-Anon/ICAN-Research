# 失败原因与接口缺陷分析：`20261220-unimate-condition-validation-r01`

本文件区分两类完全不同性质的问题：**（A）自定义适配层 `Box2UniMate_A` 的掩码缺陷** 与 **（B）UniMate 原生替换式 ODE 采样器在稀疏关键帧上的固有局限**。所有结论均有源码行号与量化实验支撑。

---

## A. 已定位并修复：历史 `Box2UniMate_A` 的 RIC–FK 解耦（自定义代码问题）

### A1. 根因一：HML 父子旋转槽位错配（`unimate/utils/motion_utils.py:101-104, 251-285`）
- UniMate 的 12 维运动特征中，对每个非根关节 `j >= 1`，`features[t, j, 3:9]` 存的是**父节点 `parents[j]` 的局部旋转**，而不是 `j` 自身的旋转。
- `recover_unimate_anim_from_rot`（第 420 行）和 `recover_unimate_joint_pos_from_rot`（第 388 行）**完全不读取 `features[:, :, 0:3]`（`RIFKE_pos`）**，仅用 `3:9` 的旋转做 FK。
- 历史 `Box2UniMate_A`（`run_unimate_batch.py:154-164`）只锁了 `mask[0, end_effector, 0:3, :]`（从未被 FK 读取的位置通道），导致**所有关节旋转槽位均处于自由采样状态**。

**量化验证（Dense `win60` 平均）：**
- 真实 6 段：`A0`（末端位置）`fk_ee = 0.3481 BU`，`rot_ch = 30.3°`；`A1`（扩至全链位置）`fk_ee = 0.3100 BU`，`rot_ch = 30.2°`——**只锁位置几乎完全无效**。
- 改锁运动链 HML 子槽位旋转（`A2`）后，`rot_ch` 立即从 `30.3°` 降至 **`0.0000°`**，`fk_ee` 骤降至 **`0.0671 BU`**（`A3` 位置+旋转为 **`0.0565 BU`**，`A4` 再加根速度为 **`0.0549 BU`**）。

### A2. 根因二：根节点朝向陷阱（`features[:, 0, 3:9]` 被 FK 忽略）
- `features[t, 0, 3:9]` 存的是 `root_facing_quat`，**`hml_rotations_to_bvh_quaternions` 直接忽略第 0 槽位**。
- 真实的 `Hips` 3D 旋转由其 3 个直接子节点（`1:Spine`, `2:RightUpLeg`, `3:LeftUpLeg`）的 `3:9` 槽位通过 SVD 弦均值解码得到。
- 历史实现只锁 `root [1, 3..8]`，导致 `Hips` 实际旋转完全自由。
- 在 `standing-leg-knee`（`RightUpLeg` 直接挂在 `Hips` 下）上，锁定 `Hips` 3 个子节点及右腿 HML 槽位后（`A2`/`A3`），Dense `fk_ee` 直接从 `0.419–0.671 BU` 降至 **`0.0000 BU`**。

### A3. 根因三：多分支父节点（如 `Spine2`）的 HML 冗余副本耦合
- **在 `U2` 官方 `--motion_edit` `(B, J, 1, 1)` 中意外复现的隐蔽缺陷**：
  - `Spine2`（`7`）有 3 个直接子节点：`10:LeftShoulder`、`11:RightShoulder`、`12:Neck`。
  - 当我们在 `S03_left_arm_raise` 中只放开左臂关节 `[10:LeftShoulder, 15, 18, 20, 22..26]` 时，`10:LeftShoulder` 的 `3:9` 槽位存的是 **`Spine2` 的旋转副本之一**。该副本被自由采样后，破坏了 `Spine2` 的 SVD 弦均值，导致本应锁死的其他上身关节（右臂、颈、头）产生 **`0.0553–0.0727 BU`** 漂移。
  - 在 `A2/A3/A4` 消融中同理：手臂动作（`S03/S04/S05/S07`、`standing-lifting_arm`、`tpose-arms`）由于未锁 `Spine2`（`10,11,12` 的父旋转）以及非目标肢体，尽管目标链 `rot_ch = 0.0000°`，`fk_ee` 仍残留 `0.036–0.181 BU`（`tpose-arms` 最大达 `0.181 BU`），非目标关节 `inactive_motion` 达 `0.155–0.165 BU`。
  - 一旦在 `A5` 中同时锁住非目标关节姿态（含 `Spine2` 的 3 个副本），全部 14 段 Dense 均达到 **`fk_all = 0.0000 BU`、`fk_ee = 0.0000 BU`、`RIC–FK gap = 0.0000 BU`、`inact = 0.0000 BU`**。

---

## B. 固有局限：UniMate 替换式 Euler ODE 在稀疏关键帧上的“锯齿跳变”

**这不是 `Box2UniMate_A` 的适配 Bug**，已在 `U2` 官方原生 `--inbetween` 接口（`mask = (B, 1, 1, T)`，调用官方 `build_keep_mask` 与 `generate_samples`）上完全复现。

- **现象（见 `comparisons/plots/angle_curves_comparison.png` 与 `s03_sparse_per_frame_error.png`）**：
  - 在 `S03_left_arm_raise` 上，stride-8 关键帧（`0, 8, 16, 24, 32, 40, 48, 56, 59`）处误差严格为 **`0.0000°` / `0.0000 BU`**。
  - 但紧邻关键帧的下一帧（仅隔 `0.033s`！），生成结果瞬间跳回模型先验姿态（左臂抬至 `~62°`），造成 **`0.3058–0.3360 BU`** 的非关键帧误差与 **`100.1°–111.5°`** 最大旋转偏差！
  - `A5 Sparse`（全 52 关节完整姿态锁定于关键帧）与官方 `U2 inbetween` 的逐帧误差曲线几乎完全重合：
    - 数字真值 `S01–S08`：`nkf_all = 0.1889 BU`，`jerk_p95 = 19,632.9`（而 `M7 PCHIP` 为 **`0.0003 BU`**、`jerk_p95 = 5.5`）。
    - 真实 6 段 `win60`：`nkf_all = 0.2111 BU`，`jerk_p95 = 21,753.4`（而 `M6 SLERP` 为 **`0.0049 BU` / `242.5`**，`M7 PCHIP` 为 **`0.0078 BU` / `153.8`**）。
  - 甚至在**静止**动作 `S02_standing_idle` 的 Sparse 模式下，`A5` 仍产生 `0.064–0.067 BU` 跳变；在 stride-4（每 `0.13s` 一帧）的 `standing-leg-knee` 上，`A5 Sparse` 的 `RightFoot` 误差仍高达 `0.315–0.568 BU`。

- **机理分析**：
  - `inbetween_sample_ode` 在每一步欧拉积分后仅对 `keep_mask == True` 的孤立时间点执行硬替换 `x_t = (1-t)*eps + t*x1_known`，**未在噪声空间或速度场上对相邻未掩码帧做条件训练或平滑引导**。
  - 当前权重 `unimate_uniml3d_f60_v3` 并未针对任意稀疏关键帧补全做显式条件微调（training-time masking），因此替换式采样只能在被钉住的单帧处满足约束，紧邻帧立刻落回无条件/文本条件的先验流场，形成剧烈的锯齿突变（`jerk_p95` 暴增 80×–3,500×）。

---

## C. 工程过程中的失败与修正记录

1. **`build_synthetic_and_u0.py` 初次运行报错**：SciPy `Rotation.from_quat` 不接受 `(60, 52, 4)` 形状，已改为 reshape 至 `(-1, 4)` 再还原形状。
2. **`build_synthetic_and_u0.py` 空数组 `max()` 报错**：`dataset_stats.npy` 实际将零方差通道下限裁剪为 `1e-8`（`n_zero_std = 0`），已加空数组守卫并记录 `min_std_val = 1e-8`。
3. **`eval_baselines_and_compare.py` 键名不匹配**：`rig52_meta.json` 不含 `tpos_offsets` 且 `S08` 的 limb 字段为 `"root"`，已改为直接从 `features/encoded/S01_tpose_idle.npz` 读取 `tpos_offsets` 并补齐 `"root"` 映射。
4. **`render_validation_videos.py` 环境缺失**：`unimate` 环境不含 `cv2`，已改用 `s1bbox` 环境执行。
5. **Blender 导出初版 `glb_err = 0.093–0.144m`**：初版手动构造 `m_basis` 与 glTF 骨骼轴向不一致，已立刻中止并替换为上一轮已验证的 `pb.matrix = world_to_arm @ W` + `LINEAR` fcurves 方案重导。
