# 失败案例、缺陷排查与根因分析 (`FAILURE_ANALYSIS.md`)

> 本文件如实记录本轮实验中遇到的**实现缺陷（已修复）**、**模型/表示级失败案例**及**实际工程限制**，不隐藏任何负结果。

## 一、实验过程中发现并已修复的实现缺陷

### 1.1 `solve_pelvis_rot_from_pos()` 骨盆参考向量符号错误（严重，已修复并重跑受影响分片）

- **现象**：首次跑完 `synthetic` 分片后，核查 `B1_IK` 在 `C2`（全关节精确位置）下的误差，发现 `S02_standing_idle`（静止立正）出现 `fk_pos_rms = 0.1620 BU`（`Spine` 误差恰好 `0.17093 BU = 2 × 0.0855 BU`，即骨盆被倒置 180°）。
- **根因**：[pos_rot_control_lib.py](scripts/pos_rot_control_lib.py) 原代码将骨盆 rest 上方向写为 `yr = unit(offsets[1] - offsets[0])`，但 X-Bot 的 `offsets[0]` 是根节点**全局高度** `[0, 0.8752, 0]`，而 `offsets[1]` 是 `Spine` 相对 `Hips` 的**局部偏移** `[0, 0.0855, 0.0011]`，相减导致参考上方向指向 `-Y`。
- **修复**：改为 `yr = unit(offsets[1])`，核对 `Spine2` 基向量代码无同类错误（`offsets[10]/offsets[11]/offsets[12]` 均为 `Spine2` 的局部子偏移）。
- **验证**：`S02/S03/S06` 的 `B1_IK C2` 误差瞬间降至 **`0.000000 BU`**，`N01_walk` 降至 **`0.000004 BU`**。
- **影响范围与重跑**：`C0/C1/C3/C3_root/C5`、Stage 5 `DancingBox` 及 `T3_TopX_Pure`（从纯噪声采样）均未调用该骨盆初值；已用 `--cond_filter C2,C4,C6 --merge_into_existing` 完整重跑并覆盖 `synthetic` 分片中所有受影响行，随后才启动 Stage 5、`dev` 与 `test`。

### 1.2 `kinematic_correct_r5` 参数顺序与 Broadcast 形状错误（运行前拦截修复）

- `cond_mask[:, 0, 13:15] = root_xz_mask` 缺少 `[:, None]`，在 Stage 2 单元测试中立即捕获修复。
- `kinematic_correct_r5` 正确签名为 `(raw_lrot, raw_root, init_q, init_root, obs_f, offsets, parents, blend_k, smooth_win)`，在运行前对照 `run_gpu_experiments.py` 修正。

---

## 二、已证实的模型与运动表示级失败案例

### 2.1 `C2`（仅位置）下 100% 的 Direct–FK 脱耦

- **证据（synthetic，修复后）**：`T3_TopX_Pure` 在 `C2` 下（9 次运行）**全部 9/9（100%）触发脱耦**：
  - `direct_pos_rms = 0.0000 BU`（被 clamping 死锁为 0）
  - **`fk_pos_rms = 0.3989 BU`**、**`rot_err_deg = 41.22°`**、**`jerk_p95 = 165.5`**
- **根因**：`KTJD-17` 解码时，`0:3` 仅提供根节点 `j=0` 的初始位置，其余 51 关节的蒙皮网格位置 `positions_fk` **完全由通道 `3:9`（世界系 Rest-Delta 旋转）经 FK 决定**。当只锁定 `0:3` 时，采样器可以轻松把直接位置通道钉死在目标点，但自由的 `3:9` 旋转预测仍不自洽。
- **对比**：若事后施加独立后处理 `T3_posthoc_fk_proj`（2-bone CCD，单独统计），可将 `FK` 误差压至 `0.0509 BU`（-87.2%），但旋转仍偏 `37.01°` 且高频抖动飙升至 `443.8`；因此**仅靠事后位置投影不能替代原生联合位置-旋转约束**。

### 2.2 `C3_root`（仅旋转+根平移）的镜像漂移

- 在 `S08_root_translate_yaw` 等合成动作上，`T3_TopX_Pure` 实现 **`fk_pos_rms = 0.0000 BU`、`rot_err_deg = 0.00°`**，但直接位置通道 `0:3` 仍漂移 **`0.0878 BU`**。再次证明模型内部两个输出头（位置 `0:3` 与旋转 `3:9`）在缺少彼此约束时并不严格自洽。

### 2.3 不可辨识轴向扭转（`S09` 前臂自转、`S10` 手腕滚转）

- `S09` 中 `LeftHand` 关节中心位移仅 `1.49e-16 BU`，而 `LeftForeArm` 绕骨轴旋转 `0→90°`。
- 任何仅观测关节位置（`C2`）或仅观测肢体方向（`C5`）的方法，在几何上**都无法唯一确定自转角**（`B1_IK`：`swing=0.0°`，`twist=56.3°`）。
- 值得注意的是，`T3_TopX_Pure` 在 `S09 C2` 上甚至连**可辨识的摆动**也失败（`swing=56.2°`, `twist=93.0°`），说明纯位置约束不仅不能靠先验猜对前臂扭转，反而会破坏基本摆动姿态。

### 2.4 DancingBox 实拍链路两类典型失败

1. **直接把 BBox 中心当作关节位置（`R2a_DB_pos_naive_bbox`）**：6 段实拍平均肢体方向误差高达 **`47.80°`**（`standing-leg-knee` 达 **`85.84°`**！），`FK = 0.3552 BU`，`INACT = 0.3675 BU`。原因是 PCA 包围盒中心对应**肢段中点**而非肩/肘/髋/膝关节中心。
2. **仅追踪目标肢体时，未观测肢体严重误动（`R1_DB_dir_only` / `R3_DB_pos_dir`）**：虽然目标肢体方向误差严格为 `0.00°`，但在 `T3` 纯噪声生成下，未追踪的另一侧手臂和双腿会出现大幅自由生成（`INACT = 0.2777–0.2881 BU`，远高于 `R4_DB_ik_full` 的 `0.0118 BU`）。只有提供零泄露静态/站姿基线作为初值（`R5_DB_ik_topx_guided`），才可将 `INACT` 控制在 `0.0187 BU`。

### 2.5 UniMate (`HML-12`) 无法原生测试 `C5` 与 `C2` 根朝向系局限

- `HML-12` 不含肢体方向向量通道，因此在 Stage 4 跨模型对照中如实标注 `UNSUPPORTED_NO_LIMB_DIR_CHANNEL`，避免强行注入真实旋转造成不公平对比。
- 此外，`C1` 全锁下 UniMate 在 `N08_walk_turn` 上仍产生 `fk=0.3004 BU`（根速度 `9:12` 未锁致转向平移漂移）；`C2/C4/C6` 仅位置需按零泄露 `b3_pchip` 朝向旋转至 root-facing 局部系，实际 `|RIC-FK|` 差异高达 `0.73–0.84 BU`。

### 2.6 `C3`（纯旋转无根平移）在留出集上的不稳定泛化

- 在 `dev`（`N01/N03/N04`）上，`T3_TopX_Pure` 仅凭旋转预测根平移将全局 `FK` 从 `0.4246` 降至 `0.1679 BU`（`-60.5%`）；但在未见的留出集 `test`（`N07–N12`）上却从 `0.3286` 恶化至 `0.4846 BU`（`+47.5%`），尽管局部姿态保持 `RC_FK=0.0000 / ROT=0.0°`。因此不能宣称 TopX 可稳定从纯旋转推演根轨迹。
