# 实验报告：UniMate 运动表示与控制接口验证

- **实验编号**：`20261220-unimate-condition-validation-r01`
- **目标骨架**：X-Bot 52 关节（保留原始 T-pose Rest Pose）
- **模型与环境**：`unimate_uniml3d_f60_v3`（`checkpoint_step_150000.pt`，SHA256 `f991ddd87262...`），30 FPS，`f60` 单窗口，RTX 5060 Laptop 8 GB，WSL2 Ubuntu 22.04，`unimate` 环境，Blender 4.0.2
- **数据规模**：8 段数字标准答案（`S01–S08`）+ 上一轮 6 段真实视频 `win60` 代理参考（`M5 Direct IK`），共完成 `U0`（8 组）、`U1`（16 组）、`U2`（12 组）、`A0–A5` 消融（336 组）、`M5/M6/M7` 基线对比（42 组）及 16 组 Blender `.blend`/`.glb`/`.fbx` 导出校验。

---

## 一、一句话结论

**上一轮 Dense `win60` 出现 `0.33–0.37 BU` 严重偏差的根本原因，是我们自定义的 `Box2UniMate_A` 掩码写错了通道（自定义代码问题）——它只锁了 FK 解码器根本不读的位置通道，把所有关节旋转都放开了。** 修复为 HML 子槽位旋转约束后，目标链旋转误差立刻降到 **`0.0000°`**；再加上非目标关节姿态约束（`A5`），Dense `win60` 的全 52 关节 `FK RMS`、`RIC–FK gap` 与无关肢体误动全部归零（**`0.0000 BU`**）。

**但在稀疏关键帧（Sparse）补全任务上，即使使用 UniMate 官方原生 `--inbetween` 接口和完全正确的全姿态锁定，模型仍存在固有局限**：紧邻关键帧的下一帧会剧烈跳回先验姿态，产生明显“锯齿突变”（`jerk_p95` 高达 `19,633–21,753`），误差比传统 `M6`（SLERP）和 `M7`（PCHIP）插值高 **27～630 倍**。

---

## 二、逐一回答七个核心问题

### 1. UniMate 实际接收什么数据，输出什么数据？
- 张量形状为 `(B, J, 12, T)`（X-Bot 有效部分 `J=52, T=60`，`cond` 内填充至 `J_pad=71`），其中每个关节 12 维依次为：
  - `0:3`：`RIFKE_pos`（以根节点朝向对齐的相对位置；其中根节点 `j=0` 的 `[0,2]` 是 XZ 平面线速度，`[1]` 是离地高度）。
  - `3:9`：6D 旋转（采用旋转矩阵前两列；往返误差 `4.44e-16`）。**关键约定（HML 重排）**：对所有非根关节 `j >= 1`，这里存的不是 `j` 自己，而是**父节点 `parents[j]` 的局部旋转**；而 `j=0` 存的是 `root_facing_quat`。
  - `9:12`：局部线速度 `local_vel[t] = pos[t+1] - pos[t]`（因此 `61` 帧姿态编码出 `60` 帧特征，解码回 `60` 帧姿态）。
- 详细字段与源码行号见 [INTERFACE_AUDIT.md](INTERFACE_AUDIT.md)。

### 2. 之前的位置约束为什么没有落实到骨骼动画？
因为同时踩了两个隐藏约定：
1. **FK 解码器根本不读位置通道 `0:3`**（`unimate/utils/motion_utils.py:388, 420`）。所以不管你在 `0:3` 锁得多死（`RIC error = 0.0000`），最终骨骼动画完全不管它。
2. **根节点 `j=0` 的旋转槽位 `3:9` 也被 FK 忽略**（`motion_utils.py:251-285`）。真正的 `Hips` 3D 旋转是从它的 3 个直接子节点（`1:Spine`, `2:RightUpLeg`, `3:LeftUpLeg`）的 `3:9` 槽位通过 SVD 弦均值算出来的。

历史 `Box2UniMate_A`（`A0`）只锁了 `root [1, 3..8]` 和末端关节 `0:3`，相当于**把决定骨骼姿态的所有真正旋转槽位全部放空了**。最直观的视觉证据见 `comparisons/contact_sheets/S03_left_arm_raise_dense_ablation_sheet.jpg`：`S03` 明明要求举**左臂**，`A0` 和 `A1` 却把**右臂**直直举过头顶。

### 3. 问题出现在模型本身还是自定义适配代码？
**两类问题同时存在，且已彻底分开验证：**

| 问题现象 | 归属 | 证据 |
|---|---|---|
| Dense `win60` 位置锁死但骨骼完全跑偏（`0.27–0.35 BU`） | **自定义适配代码 Bug** | `U0` 回环误差 `<= 2.96e-16 BU` / `0.0000°`；`U1` 全锁定全部 `PASS`（`0.0000`）；`A0→A2/A3/A5` 修复掩码后目标链旋转误差降为 `0.0000°`，`A5 Dense` 全身归零。 |
| 多分支父节点（如 `Spine2`）放开单条子链时拖偏其他上身关节 | **HML 表示固有耦合** | `U2` 官方 `--motion_edit` `(B, J, 1, 1)` 在 `S03` 中放开 `LeftShoulder`，连带放开了 `Spine2` 的 1/3 副本，使本应锁定的上身漂移 `0.055–0.073 BU`。 |
| Sparse 稀疏关键帧之间剧烈跳变、锯齿抖动（`jerk_p95 ≈ 20,000`） | **模型/替换式 ODE 固有局限** | 官方原生 `--inbetween` `(B, 1, 1, T)`（`U2`）与 `A5 Sparse` 曲线几乎重合（见 `s03_sparse_per_frame_error.png`）：关键帧误差 `0.0000`，仅隔 1 帧就瞬间跳回先验姿态。 |

### 4. 哪种约束方式表现最好？（Dense 单窗口结果）

| 约束方案 | 约束内容 | 数字真值 `S01–S08`：`fk_ee` / `fk_all` / `gap` / `rot_ch` / `jerk95` | 真实 6 段 `win60`（vs M5）：`fk_ee` / `fk_all` / `gap` / `rot_ch` / `jerk95` |
|---|---|---|---|
| **`A0`** | 历史基线：末端 `0:3` + 根 `[1,3..8]` | `0.2701 / 0.2537 / 0.0782 / 26.8° / 901.6` | `0.3481 / 0.2696 / 0.0736 / 30.3° / 883.1` |
| **`A1`** | 运动链 `0:3` + 根 `[1,3..8]` | `0.2548 / 0.2476 / 0.0786 / 25.8° / 895.7` | `0.3100 / 0.2619 / 0.0748 / 30.2° / 928.6` |
| **`A2`** | 运动链 HML 旋转 + `Hips` 3 子槽 + 根 | `0.0815 / 0.1540 / 0.1271 / 0.0000° / 440.1` | `0.0671 / 0.1663 / 0.1282 / 0.0000° / 492.9` |
| **`A3`** | `A1 + A2`（链位置 + HML 旋转） | `0.0690 / 0.1473 / 0.1019 / 0.0000° / 517.7` | `0.0565 / 0.1570 / 0.1049 / 0.0000° / 564.4` |
| **`A4`** | `A3` + 链速度 `9:12` + 根 `[0,2,9..11]` | `0.0680 / 0.1468 / 0.1014 / 0.0000° / 523.2` | `0.0549 / 0.1561 / 0.1041 / 0.0000° / 554.7` |
| **`A5`** | **`A3` + 非目标关节姿态（含 `Spine2`）** | **`0.0000 / 0.0000 / 0.0000 / 0.0000° / 1.2`** | **`0.0000 / 0.0000 / 0.0000 / 0.0000° / 310.0`** |

- **解释**：在仅靠 `A2/A3/A4` 时，`standing-leg-knee`（`RightUpLeg` 直接挂在已锁定的 `Hips` 下）的末端误差已经精确为 **`0.0000 BU`**；而手臂动作（`S03/S04/S05/S07`、`standing-lifting_arm`、`tpose-arms`）因为双肩共同父节点 `Spine2` 未被锁住，躯干自由晃动导致末端仍残留 `0.036–0.181 BU`，非目标肢体仍自由摆动（`inact = 0.155–0.165 BU`）。**只有 `A5`（同时约束非目标关节姿态）彻底消除了静止漂移、躯干带动偏差与无关肢体误动。**
- 在 `A4` 中补锁根速度 `[0,2,9,10,11]` 可以完全消除根节点 XZ 积分漂移（例如 `S02`: `0.021 → 0.000 BU`）。

### 5. 修复后的方法是否超过传统插值？（Sparse 公平对比）

在**完全相同的关键帧时刻、完整姿态信息**下，分别统计关键帧（`kf_all`）与未观测中间帧（`nkf_all`）：

| 方法（Sparse） | 数字真值 `S01–S08`：`kf_all` / `nkf_all` / `rot_ch` / `jerk95` | 真实 6 段 `win60`（vs M5）：`kf_all` / `nkf_all` / `rot_ch` / `jerk95` |
|---|---|---|
| `A0`（仅末端位置） | `0.2720 / 0.2719 / 27.7° / 511.6` | `0.2887 / 0.2904 / 32.4° / 525.0` |
| `A3`（链位置+旋转） | `0.1476 / 0.2429 / 16.8° / 15,493.8` | `0.1530 / 0.2588 / 19.6° / 19,812.7` |
| `A5`（全 52 关节完整姿态） | `0.0000 / 0.1889 / 15.7° / 19,632.9` | `0.0000 / 0.2111 / 19.0° / 21,753.4` |
| **`M6`（四元数 SLERP）** | **`0.0000 / 0.0013 / 0.08° / 56.0`** | **`0.0000 / 0.0049 / 0.49° / 242.5`** |
| **`M7`（旋转向量 PCHIP）** | **`0.0000 / 0.0003 / 0.02° / 5.5`** | **`0.0000 / 0.0078 / 0.73° / 153.8`** |

**结论非常明确：没有超过。** 在低遮挡、简单平滑动作的稀疏关键帧补全上，UniMate 替换式采样远差于确定性 SLERP/PCHIP 插值。

### 6. 哪些问题已经解决，哪些仍未解决？

**已解决：**
- [x] `U0` 编码/解码回环达到机器精度（`<= 2.96e-16 BU`，`0.0000°`），验证 `S08` 根平移与偏航无 `orients` 差异。
- [x] `U1` 全锁定全部通过（8 段 × 2 种子，`kept_err = 0.00e+00`，种子间差异 `0.00e+00`）。
- [x] 明确定位并修复 `Box2UniMate_A` 的 HML 父子旋转槽位与 `Hips` 3 子节点掩码。
- [x] Dense `win60` 末端 FK RMS 从 `0.3267–0.3688 BU` 降至 `0.0549 BU`（`A4`）/ **`0.0000 BU`（`A5`）**；静止漂移与非目标肢体误动在 `A5` 下彻底消除。
- [x] 并行 `B=6` 采样器已验证与官方 `generate_samples` 逐比特一致（`max|diff| = 0.000e+00`）。
- [x] 16 组 Blender `.blend`/`.glb`/`.fbx` 导出回读校验全部通过（`src_err = 0.000001`，`glb_err = 0.000001`）。

**仍未解决：**
- [ ] **稀疏关键帧的锯齿跳变与高 `jerk`**：属于当前权重 + 替换式 Euler ODE 的固有行为，单靠改掩码无法解决。
- [ ] **仅约束目标链（不锁非目标关节）时的全身稳定性**：当 `Spine2` 等上游分支节点未锁定时，双臂动作仍会出现 `0.16–0.18 BU` 的躯干连带偏移，不同种子间方差达 `0.04–0.37 BU`（见 `metrics/seed_variance.json`）。
- [ ] **真实视频无独立动捕真值**：本轮 6 段真实视频仍以 `M5 Direct IK` 作为代理参考，只能证明与 IK 的一致性；与真实物理动作的绝对精度对比仍依赖 `S01–S08` 数字真值或后续独立真值采集。

### 7. 下一步应该如何研究稀疏关键帧和缺失运动补全？
1. **工程上立即采用混合分工**：
   - 对于观测完整、简单平滑的动作片段，直接用 `M6` SLERP / `M7` PCHIP 或 `A5 Dense` 作为零抖动主干，不要把 UniMate 替换式采样当“平滑插值器”使用。
   - 如需在 UniMate 中锁定任何关节或局部肢体，必须使用本轮建立的 **HML 子槽位掩码构造器**（`build_ablation_mask`），并显式锁住 `Hips` 3 个子节点及上游多分支父节点（如 `Spine2`）。
2. **研究上真正测试生成模型价值的正确赛道**：
   - 将补全任务改为**大跨度缺失（如 1–2 秒长遮挡）或仅观测单肢体、需要生成自然全身协调/惯性动作**的场景——在这些场景中 SLERP/PCHIP 本身会失效或僵硬。
   - 针对稀疏关键帧锯齿跳变，优先尝试：（a）**以 SLERP/PCHIP 初值做局部噪声注入（SDEdit / img2img refinement）**，而不是从纯噪声硬替换；（b）**在训练阶段引入随机关键帧掩码微调（true in-betweening training）** 或 **引导式 ODE（gradient guidance / RePaint resampling）**。

---

## 三、主要可视化与产物索引

- **诊断图表**：
  - [ablation_dense_fk_and_gap.png](comparisons/plots/ablation_dense_fk_and_gap.png)：Dense `A0–A5` 误差与 RIC–FK 一致性对比
  - [sparse_kf_vs_nonkf_fairness.png](comparisons/plots/sparse_kf_vs_nonkf_fairness.png)：Sparse 关键帧与非关键帧公平对比
  - [idle_drift_and_inactive_motion.png](comparisons/plots/idle_drift_and_inactive_motion.png)：静止漂移与非目标肢体误动
  - [angle_curves_comparison.png](comparisons/plots/angle_curves_comparison.png)：4 段代表动作关节角度曲线（一眼看清 `A0` 跑偏、`A3` 精确、`A5 Sparse` 锯齿与 `M7` 平滑）
  - [s03_sparse_per_frame_error.png](comparisons/plots/s03_sparse_per_frame_error.png)：`S03` 逐帧误差（`U2` 官方与 `A5 Sparse` 锯齿重合）
- **同步对比视频与拼接图**：`comparisons/videos/`（14 段 30 FPS 对比视频，已用 Windows `ffmpeg` 转码 H.264 上传至[飞书云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/WC1Qf7xYRlMMfOdNdO1cOLuBnD9)并附 `summary_validation_reel.mp4`）、`comparisons/contact_sheets/`（14 张关键帧拼接图）
- **可编辑 Blender 资产**：`animations/`（16 组 `.blend`/`.glb`/`.fbx` + `export_check.json`，全部 `glb_roundtrip_max_err = 1e-6`；大体积二进制产物已分卷打包上传至飞书云盘）
- **指标与清单**：`metrics/U0_roundtrip.json`、`U1_full_lock.json`、`U2_official.json`、`ablations_all.json`、`baselines_m5_m6_m7.json`、`summary_comparison.csv`、`summary_by_method.json`、`seed_variance.json`、`blender_export_audit.json`、`feishu_drive_upload.json`、`ARTIFACT_MANIFEST.csv`、`manifest.json`
- **归档说明**：轻量化文档、脚本、指标、图表与拼接图已推送 GitHub；全部 32 份大体积二进制文件（229.56 MB：14 段 H.264 对比视频 + 1 段汇总集锦 + 16 组 Blender 动画分卷 ZIP + 编码特征与 `U0/U1/U2`/基线 ZIP + 336 组消融分卷 ZIP + `README_drive.txt`）已上传至[飞书云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/WC1Qf7xYRlMMfOdNdO1cOLuBnD9)（每包 ≤ 17 MB 独立可解压）。
