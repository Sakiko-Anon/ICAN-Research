# TopX (`KTJD-17`) 运动表示与控制接口审计 (`INTERFACE_AUDIT.md`)

> 本报告所有结论均直接基于 `topx/TopX-OOD-Code`（Git commit `44d00199a7174747520786a0f418cb5a20d4aef5`）源码核实，并对照 `UniMate` `HML-12` 实现进行工程差异分析。

---

## 一、坐标系、拓扑与 Rest Pose 规范

- **官方规范坐标系**（`scripts/generate.py:9-15, 193-200, 825`）：
  - `+Y` 向上，`+Z` 向前，`+X` 为角色左侧（`up × forward`）。
  - 静止姿态（Rest Pose）贴地：`min_y = 0.0`，根节点 `x = z = 0.0`。
  - 骨架尺度：`s_rig = ||P_max - P_min||_2`（Rest Pose 包围盒对角线长度）。
- **X-Bot 52 对齐核实**（`scripts/verify_env_and_xbot.py` & `topx/scripts/build_xbot52_cache.py`）：
  - 实测 X-Bot 52 已有坐标与 TopX 完全一致：`side_check` **44/44** 左右关节全部命中 `+X = left`，推算朝向 `[-1.14e-5, 0.0, 1.0]`（严格 `+Z`），`LeftToeBase - LeftFoot = [0, -0.0733, +0.0899]`。
  - `s_rig = 1.9953375877986603`，`Hips = [0, 0.8752, 0]`，`Head.y = 1.3423`。
  - 父前于子（`parents[0] = -1` 且 `0 <= parents[j] < j`）：**严格满足**。
- **Rest Frame 约定**（`scripts/generate.py:223-262`）：
  - TopX 推理管线使用 `continuation_frames(parents, P)`：将每个关节的局部 `+Y` 轴通过最短弧旋转对齐至主子骨骼方向（根关节对齐世界 `+Y`）。
  - 关键性质：**世界系 Rest-Delta 旋转 `W[t, j] = R_global[t, j] @ R_rest_global[j]^T` 与局部 Rest Frame 约定无关**。
  - 因此，适配器 `box2topx_adapter.py` 在编码时将 X-Bot 的单位 Rest 局部旋转转换至 TopX `continuation_frames` 约定，以匹配模型训练时的 `struct_feats` / `offset_parent_local`；解码时通过 `W_local[j] = W[parent]^T @ W[j]` 无损还原回 X-Bot 原始 T-pose 局部四元数，**完全保留 X-Bot 原始 T-pose Rest Pose**。

---

## 二、`KTJD-17` 17 维运动特征完整通道表

源码依据：`src/data/ktjd17/codec.py:17, 468-579`、`src/data/ktjd17/decoder.py:103-144`。

**全程 float64 编解码；`T` 个输入姿态帧精确对应 `T` 个运动特征帧（无 UniMate 的 `61 → 60` 帧差）。**

| 通道索引 | 维度 | 适用关节 | 定义与公式 | 与隐藏帧依赖 |
|---:|---:|---|---|---|
| `0:3` | 3 | 全部 `J` | `q_position = positions_absolute - [smooth_root_x, 0, smooth_root_z]`（`ground_shift_y` 使整段 `min_y = 0`） | 若 `smooth_root_xz` 用整段 `filtfilt`，则依赖整段；**适配器仅从已知观测初始化计算，零泄露** |
| `3:9` | 6 | 全部 `J` | 列主序 `cont6d`（`R[:,0], R[:,1]`），编码**关节自身**世界系 Rest-Delta `delta[j] = R_global[j] @ R_rest_global[j]^T` | **无**（严格单帧单关节） |
| `9:12` | 3 | 全部 `J` | `world_velocity = (pos[t+1] - pos[t]) * fps`（末帧复制 `t-2`） | **依赖 `t+1`！稀疏关键帧严禁锁定** |
| `12` | 1 | 全部 `J` | 代理接触标志 `contact = (y/s_rig <= tau_h) & (‖v‖/s_rig <= tau_v)` | **依赖 `t+1` 速度！稀疏关键帧严禁锁定** |
| `13:15` | 2 | **仅根关节 `j=0`**（`j>=1` 严格为 0） | `smooth_stored = smooth_root_xz - origin_xz`（4 阶 1 Hz 巴特沃斯 `filtfilt`，短序列回退 OLS 直线） | 同 `0:3`，适配器仅从观测初值计算 |
| `15:17` | 2 | **仅根关节 `j=0`**（`j>=1` 严格为 0） | 水平朝向单位向量 `(fwd_z, fwd_x)`（由 `carrier_joint=0` 的 `u_forward_local` 投影得到） | **无**（严格单帧） |

> **说明**：TopX 开源推理仓库未硬编码训练集构建时的 `tau_h`, `tau_v`, `eps_h`；本适配器采用 `tau_h = 0.02`, `tau_v = 0.05`, `eps_h = 1e-3`（仅影响代理接触二值通道 `12` 与奇异朝向判断），并在 `INTERFACE_AUDIT.md` 中明确登记。

### 解码双路径（`decode_ktjd17`, `decoder.py:103-144`）

1. **直接位置路径（`positions_direct`）**：
   `direct[..., 0:3] = motion[..., 0:3] + [motion[:, 0, 13], 0, motion[:, 0, 14]]`
2. **旋转 FK 路径（`positions_fk`）**：
   - `delta = decode_column_cont6d(motion[..., 3:9])`（Gram-Schmidt 正交化）
   - `R_global[j] = delta[j] @ R_rest_global[j]`
   - `R_local[j] = R_global[parent]^T @ R_global[j]`
   - `positions_fk = fk_from_global_rotations(parents, direct[:, 0], R_global, offset_parent_local)`

注意：**官方导出 BVH 与本实验评估均使用 `positions_fk`（真实骨骼旋转驱动网格）**，同时记录 `|positions_direct - positions_fk|` 用于诊断表示自洽性。

---

## 三、免统计量 Rest-Pose 归一化（`scripts/generate.py:65, 496-520`）

无需任何数据集全局均值/方差文件：

- **均值 `mu [J, 17]`**：骨架自身 Rest Pose 的 KTJD-17 通道值（`P_rest` 去根 XZ、单位 `cont6d [1,0,0,0,1,0]`、`heading [1,0]`）。
- **标准差 `sd [J, 17]`**：`s_rig / GAINS`（减去 `_STD_FLOOR = 1e-6`），其余通道为 `1.0`：
  - `0:3`（位置）：`GAINS[0] = 3.867547101351066`
  - `9:12`（速度）：`GAINS[1] = 2.943516881261983`
  - `13:15`（根轨迹）：`GAINS[2] = 3.3212471860907744`
- **有效通道掩码 `channel_valid [J, 17]`**：全部关节 `0:13` 有效，仅根关节 `j=0` 的 `13:17` 有效。

---

## 四、模型结构与 Flow Matching 采样机制

源码依据：`src/models/v2/dit_motion.py:121-362`、`src/models/v2/hk_rope.py`、`src/models/v2/frame_rope.py`、`src/data/skeleton_spectral.py`。

- **架构 (`InContextMotionDiT`)**：分解式 **帧注意力 × 关节注意力** Transformer（DiT），每个 `(frame, joint)` 单元为一个 token。
  - **时间轴**：Frame RoPE（`frame_rope_cos_sin`，无固定长度位置表，原生支持最长 **240 帧**，权重内 `max_T = 4096`）。
  - **关节轴**：**HK-RoPE**（树归一化拉普拉斯的热核签名 HKS，8 个扩散时间尺度 `0.25 .. 32`）+ 树测地距离偏置 `joint_bias` + 方向性 LCA 步数嵌入 `e_up`/`e_down` + 骨架结构特征 `struct_feats` (8D + 6D 世界 rest 方向/位置)。
  - **序列布局**：`[rest demo (1 frame) | target (Tt frames)]`。第 0 帧始终保持干净 Rest Pose（`is_target=False`），目标帧从噪声生成（`is_target=True`）。
- **关键预测目标与采样公式 (`dit_motion.py:305-362`)**：
  - **预测干净数据 `x1_pred`（非速度 `v`！）**。
  - 线性流路径：`x_t = (1 - t) * x_0 + t * x_1`，`t` 从 `0`（纯噪声）到 `1`（干净运动）。
  - 默认 `steps = 50`，Euler 步长：
    `step = (x1_pred - x) / (steps - i)`
    `x = where(is_target, x + step, x_ref)`
  - 文本引导 CFG：`x1_pred = x_du + cfg_text * (x_dt - x_du)`。

### 原生能力 vs 本项目自定义扩展

| 功能 | 官方原生支持 | 本项目状态 |
|---|---|---|
| 纯文本驱动生成（`T1`） | **原生支持**（`is_target` + `sample()`） | 直接调用官方路径 |
| Rest Pose 1 帧参考锁定 | **原生支持**（`is_target[:, 0] = False`） | 直接复用 |
| 密集帧/关节/通道条件锁定（`T2`） | **无原生接口**（`is_target` 仅帧级） | **自定义适配扩展**（`cond_mask` 逐步 clamping） |
| 稀疏关键帧 / 局部肢体缺失掩码（`T3`） | **无原生接口** | **自定义适配扩展**（`cond_mask` 逐步 clamping） |
| 插值初值 + 部分加噪 Flow Matching 修正（`T4`） | **无原生接口** | **自定义适配扩展**（`x_{t_s} = (1-t_s)*noise + t_s*x_init`） |

---

## 五、TopX (`KTJD-17`) vs UniMate (`HML-12`) 工程核心差异对比

| 维度 | UniMate (`HML-12`) | TopX (`KTJD-17`) |
|---|---|---|
| 每关节特征维数 | 12 | 17 |
| 旋转归属 | **HML 父→子错位存储**（多子节点 `Hips`/`Spine2` 存在冗余副本！） | **严格归属关节自身**（无错位、无冗余副本） |
| 旋转坐标系 | 相对根朝向局部系 | 世界系 Rest-Delta（与局部 Rest 约定解耦） |
| 根朝向 `root_facing` | 编码存在但 `compute_rifke` 中 `root[0,2]` 恒为 `0` | 独立显式通道 `root[15:17]` `(fwd_z, fwd_x)` |
| 帧数关系 | `61` 姿态帧 → `60` 特征帧 | **`T` 姿态帧 → `T` 特征帧（严格对齐）** |
| 归一化 | 依赖特定骨架训练集均值/方差 | **免统计量 Rest-Pose 归一化** |
| 原生生成长度 | `60` 帧（2.0 s @ 30 FPS） | **`<= 240` 帧（8.0 s @ 30 FPS）** |
| 文本编码器 | Flan-T5-Base（本地离线可用） | LLM2Vec Llama-3-8B-Instruct（**HuggingFace 门禁 401，需 Token**） |
| Flow 预测目标 | 速度场 `v` | 干净数据 `x_1` |
| 编解码回环精度（X-Bot 52） | `<= 2.96e-16 BU / 0.0000°`（float64） | **`5.2e-9 ~ 1.5e-8 BU / 0.0000°`**（float32 归一化存储，`bl_err <= 4.4e-16 BU`） |
