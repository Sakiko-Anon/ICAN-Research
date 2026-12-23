# TopX (`KTJD-17`) 位置与旋转控制接口审计 (`INTERFACE_AUDIT.md`)

> 本审计在 `20261221-box2topx-r01/INTERFACE_AUDIT.md` 基础上，针对**位置与旋转解耦控制**、**独立掩码粒度**、**根通道耦合**、**父子锁冲突**与 **UniMate `HML-12` 可比性**进行补充核实。

---

## 一、`KTJD-17` 通道职责与控制粒度

依据：`topx/TopX-OOD-Code/src/data/ktjd17/codec.py`、`src/data/ktjd17/decoder.py`、`scripts/generate.py`。

| 通道 | 含义 | 适用关节 | 单帧独立性 | 对 FK 解码的影响 |
|---|---|---|---|---|
| `0:3` | 关节位置（减去平滑根水平轨迹，`min_y=0`） | 全部 52 | **仅当 `smooth_root_xz` 无泄露时独立** | **仅影响根节点 `j=0` 的初始位置！** 其余 51 个关节的 `positions_fk` 完全忽略 `0:3` |
| `3:9` | 关节自身世界系 Rest-Delta 列主序 `cont6d` | 全部 52 | **严格单帧单关节** | **唯一决定全部 52 关节骨骼朝向与 `positions_fk` 相对形状的通道！** |
| `9:12` | 世界系速度 `(pos[t+1]-pos[t])*fps` | 全部 52 | **依赖 `t+1`（严禁在孤立关键帧锁定）** | 无直接影响（仅通过模型内部注意力间接耦合） |
| `12` | 代理接触标志 | 全部 52 | **依赖 `t+1` 速度（严禁在孤立关键帧锁定）** | 无直接影响 |
| `13:15` | 根节点水平轨迹 `smooth_root_xz - origin_xz` | 仅 `j=0` | 若用整段 `filtfilt` 则跨帧泄露；**本实验仅用已知观测构造** | 决定全部关节 `positions_direct` 与 `positions_fk` 的水平平移 |
| `15:17` | 根节点朝向 `(fwd_z, fwd_x)` | 仅 `j=0` | **严格单帧** | 无直接 FK 影响（朝向已在 `j=0` 的 `3:9` 中）；仅提供水平朝向线索 |

### 关键架构发现（直接影响 `C2` 与 `C3` 的预期行为）

1. **`positions_direct` 与 `positions_fk` 的结构性解耦**：
   - `decoder.py:103-144` 中：
     - `positions_direct = ch[0:3] + [ch[0,13], 0, ch[0,14]]`
     - `positions_fk = FK(root_pos = ch[0,0:3] + [ch[0,13], 0, ch[0,14]], R_global = decode_cont6d(ch[3:9]))`
   - 这意味着：**当仅锁定 `0:3`（`C2` 位置约束）时，逐步 clamping 会把 `direct_pos_rms` 精确压到 `0`，但若 DiT 去噪预测的 `3:9` 旋转与 `0:3` 位置不自洽，`positions_fk`（实际蒙皮动画）仍会出现大幅位置偏差！**
2. **父子关节锁定的耦合差异**：
   - 因为 `3:9` 是**世界系 Rest-Delta 旋转**（非局部旋转），单独锁定子关节 `j` 的 `3:9` 不会把父关节 `p` 的旋转错误直接叠加到 `j` 的世界朝向上，但会在 `FK` 还原局部旋转 `R_local[j] = R_global[p]^T @ R_global[j]` 时把不一致转嫁到 `j` 的**相对关节角**上，并使子关节的 `positions_fk` 位置随父关节漂移。
   - **反过来**，在 `C3`（仅旋转）中，锁定全部关节的 `3:9` 可以严格锁定全部骨骼的朝向与相对位置；**只要根节点 `j=0` 的位置（`0:3` + `13:15`）固定或已知，FK 位置即可达到机器精度；若根节点平移未知，则全身会产生一个刚性水平/垂直平移残差（与模型局部姿态恢复无关）。**
3. **根节点平滑泄露风险**：
   - 原生 `encode_ktjd17_channels` 对全序列 `root_xz` 执行 4 阶 1 Hz `filtfilt` 零相位滤波。在**稀疏关键帧**或**连续缺失**实验中，如果直接对包含隐藏帧的完整序列调用 `encode_motion` 再掩码，会把隐藏帧的根轨迹通过 `0:3` 与 `13:15` 泄露给模型。
   - **本实验修复**：`pos_rot_control_lib.py` 中的 `encode_zero_leakage_condition()` 仅接收**被掩码观测后的序列**，在计算条件张量前将隐藏帧全部替换为无泄露插值/常量初值，再通过独立单元测试验证“篡改任意隐藏帧后条件张量 `max_abs_diff == 0.0`”。

---

## 二、官方原生能力 vs 本项目新增接口

| 接口 | 官方原生 TopX (`44d0019`) | 本项目自定义扩展 (`pos_rot_control_lib.py`) |
|---|---|---|
| 纯文本驱动生成 (`C0`) | **原生支持** (`dit_motion.sample`) | 直接复用 |
| 1 帧 Rest Pose 锁定 | **原生支持** (`is_target[:, 0]=False`) | 直接复用 |
| 独立位置掩码 `pos_mask [T, J]` | 无原生接口 | **新增**：仅锁定 `0:3`（及可选 `13:15`） |
| 独立旋转掩码 `rot_mask [T, J]` | 无原生接口 | **新增**：仅锁定 `3:9`（及可选 `15:17`） |
| 分关节/分帧混合掩码 (`C4`/`C5`/`C6`) | 无原生接口 | **新增**：按 `(t, j)` 组合位置、旋转、根平移、根朝向掩码 |
| 零泄露位置-only 解析 IK (`solve_pos_only_ik`) | 无 | **新增**：仅用观测位置或肢体方向解算局部/世界旋转（不读取 GT 旋转） |
| 部分加噪 Flow Matching 修正 (`T4`) | 无原生接口 | **沿用并扩展**：从 `x_{t_s}=(1-t_s)*noise + t_s*x_init` 开始采样 |
| 独立 FK 位置投影修正 (`posthoc_fk_proj`) | 无 | **新增（隔离报告）**：事后 2-bone CCD/解析投影对齐位置约束，不并入原生 TopX 统计 |

---

## 三、UniMate (`HML-12`) 对照接口支持性核查

依据：`experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/common_refinement.py` 与 `20261220-unimate-condition-validation-r01/INTERFACE_AUDIT.md`。

| 条件 | UniMate (`HML-12`) 支持情况 | 原因说明 |
|---|---|---|
| `C0` (Rest + Text) | 支持（文本用 Flan-T5，原生生成） | 不同文本编码器，仅作定性参考 |
| `C1` (Full Pos + Rot) | **支持** | 锁定 `0:3` RIFKE 位置 + `3:9` HML 父→子旋转槽位 |
| `C2` (Pos Only) | **支持（原生历史方式 `A1`）** | 可仅锁定 `0:3` RIFKE 位置，但历史已证实存在严重 `RIC-FK` 脱耦（`0.33–0.37 BU`）；本轮在代表样本上直接复测 `U1` 对比 |
| `C3` (Rot Only) | **支持（需注意 HML 槽位错位）** | 锁定 `3:9` 旋转槽位（多子节点 `Hips`/`Spine2` 存在冗余副本，需严格按子槽位掩码） |
| `C4` (Partial Pos) | **支持** | 锁定部分关节 `0:3` |
| `C5` (Limb Dir + Sparse Pos) | **不原生支持** | `HML-12` 无直接肢体方向向量通道，需先经相同零泄露 IK 转旋转/位置 |
| `C6` (Noisy/Missing Pos) | **支持** | 仅锁定带噪且未缺失的 `0:3` |
