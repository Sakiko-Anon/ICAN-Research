# UniMate 运动表示与控制接口源码审计（INTERFACE_AUDIT.md）

**实验编号：** `20261220-unimate-condition-validation-r01`
**审计目标：** 逐行核对 UniMate 官方源码（`unimate/UniMate_Local/UniMate/`，模型 `unimate_uniml3d_f60_v3`）与当前 `Box2UniMate_A` 适配代码，定位 `RIC` 位置误差为 `0.0000` 而 `FK` 解码位置误差高达 `0.33–0.75 BU` 的确切根因。

---

## 一、完整数据流向

```text
X-Bot 52 关节原始动画（T 帧姿态，BFS 排序，T-pose Rest Pose，y_min = 0）
  │
  ├─ canonicalize_anim()                     [data_process/utils/skeleton.py]
  │    → 统一尺度、朝向（首帧面对 +Z）、接地（y_min = 0）
  │
  ├─ compute_rots_from_tpos()                [unimate/utils/motion_utils.py:36-73]
  │    → 相对 T-pose 的局部旋转（消除 Rest Pose 偏置）
  │
  ├─ compute_unimate_motion_feats()          [unimate/utils/motion_utils.py:154-179]
  │    → (T-1, 52, 12) = [RIFKE_pos(3) | HML_reordered_rot6d(6) | local_vel(3)]
  │
  ├─ apply_normalization()                   [unimate/dataset/transforms.py:94-107]
  │    → 按 dataset_stats.npy 的 (mean_root, std_root) 与 (mean_local, std_local) 归一化
  │    → 注意：std_root 中 [0, 2, 4, 6, 7, 8] 均为 0，经 nan_to_num 置 0
  │
  ├─ 补齐到固定窗口 & 维度转置
  │    → 模型张量 x shape = (B, J_max=71, D=12, T_max=60)，dtype = float32
  │    → 仅前 52 个关节有效（joint_mask[:, :52] = True）
  │
  ├─ inbetween_sample_ode()                  [unimate/inference/motion_inbetweening.py:119-199]
  │    → 50 步固定步长 Euler ODE 替换采样：
  │       x_t = where(keep_mask, (1-t)*eps + t*x1_known, x_t)
  │    → keep_mask 可广播到 (B, J, D, T)（支持帧/关节/通道任意粒度）
  │
  ├─ 反归一化 & 截取有效长度 (count, 52, 12)
  │    → feat = g[0, :52, :, :count].transpose(2, 0, 1) * std + mean
  │
  ├─ 动画解码：recover_unimate_anim_from_rot() [unimate/utils/motion_utils.py:391-422]
  │    ├─ recover_unimate_root_quat_and_pos(data[:, 0])
  │    │    → 读 root[3:9] 得 facing_quat；读 root[9,11] 积分得 XZ；读 root[1] 得 Y
  │    ├─ hml_rotations_to_bvh_quaternions(data[:, :, 3:9], parents)
  │    │    → 【核心！】读子槽位 hml[child] 还原 bvh[parent]（多子关节取 SO(3) SVD 弦均值）
  │    │    → 完全忽略 data[:, 0, 3:9] 与 data[:, :, 0:3] 及非根 data[:, :, 9:12]！
  │    └─ Animation(rotations=bvh_rots, positions=anim_positions, offsets=offsets, parents=parents, orients=r_rot_quat)
  │
  └─ Blender / 网格驱动（FK 计算固定骨长世界位置，导出 .blend/.glb/.fbx）
```

---

## 二、12 维运动特征通道索引表

源码依据：`unimate/utils/motion_utils.py:154-179, 323-388` 与 `Quaternions.rotation_matrix(cont6d=True)`（`site-packages/Quaternions.py`）。

| 通道索引 | 维度 | 普通关节（`j >= 1`）含义 | 根节点（`j = 0, Hips`）含义 | 解码 FK 时是否读取？ |
|---|---:|---|---|---|
| `0` | 1 | `RIFKE_pos.x`（根朝向系相对 X） | 恒 `0`（`std_root = 0`） | **否** |
| `1` | 1 | `RIFKE_pos.y`（绝对高度 Y） | `root_pos.y`（绝对高度 Y） | 仅 `j=0` 读作根高 |
| `2` | 1 | `RIFKE_pos.z`（根朝向系相对 Z） | 恒 `0`（`std_root = 0`） | **否** |
| `3:9` | 6 | **`parents[j]` 的 T-pose 相对局部旋转 6D**（前两**列**！） | `root_facing_quat` 的 6D（`std_root[4,6,7,8]=0`） | `j>=1`：**是（核心！）**；`j=0`：**否（被忽略！）** |
| `9` | 1 | `local_vel.x`（`t → t+1`，下一帧朝向系） | 根平面速度 `vx`（累计积分） | 仅 `j=0` 积分得根 X |
| `10` | 1 | `local_vel.y` | 根垂直速度 `vy` | **否**（高度直接读 `ch 1`） |
| `11` | 1 | `local_vel.z` | 根平面速度 `vz`（累计积分） | 仅 `j=0` 积分得根 Z |

> **文档勘误发现**：`unimate/utils/rotation_conversions.py:5` 注释写为 *"the first two rows"*，但实际实现 `Quaternions.rotation_matrix(cont6d=True)` 与 `_gram_schmidt_np`（第 84–91 行）均使用旋转矩阵的**前两列**；经 U0 随机旋转实测往返误差为 `4.44e-16`（编码/解码内部自洽）。

---

## 三、XBot52（BFS 排序）关键 HML 旋转存储槽位表

源码依据：`unimate/utils/motion_utils.py:101-104, 251-285` 与 `rig52/cond.npy`（真实层级实测提取）：

| 要控制的真实关节（`bvh[p]`） | 实际存放该关节旋转的 UniMate 槽位（`hml[child]` 的 `3:9`） | 子槽位数（多子取弦均值） |
|---|---|---:|
| `0:Hips`（骨盆 3D 姿态） | `1:Spine`, `2:RightUpLeg`, `3:LeftUpLeg` | 3 |
| `7:Spine2`（上胸） | `10:LeftShoulder`, `11:RightShoulder`, `12:Neck` | 3 |
| `10:LeftShoulder` | `15:LeftArm` | 1 |
| `15:LeftArm`（左上臂） | `18:LeftForeArm` | 1 |
| `18:LeftForeArm`（左肘/前臂） | `20:LeftHand` | 1 |
| `20:LeftHand`（左手腕） | `22:LeftHandThumb1`, `23:LeftHandPinky1`, `24:LeftHandRing1`, `25:LeftHandIndex1`, `26:LeftHandMiddle1` | 5 |
| `11:RightShoulder` | `16:RightArm` | 1 |
| `16:RightArm`（右上臂） | `19:RightForeArm` | 1 |
| `19:RightForeArm`（右肘/前臂） | `21:RightHand` | 1 |
| `21:RightHand`（右手腕） | `27:RightHandThumb1`, `28:RightHandPinky1`, `29:RightHandRing1`, `30:RightHandIndex1`, `31:RightHandMiddle1` | 5 |
| `2:RightUpLeg`（右大腿） | `5:RightLeg` | 1 |
| `5:RightLeg`（右膝/小腿） | `8:RightFoot` | 1 |
| `8:RightFoot`（右脚踝） | `13:RightToeBase` | 1 |

---

## 四、归一化统计与模型配置核对

- 权重配置 `outputs/unimate_uniml3d_f60_v3/config.json`：
  - `topology_condition_type = "tpos"`，`motion_repr = "unimate"`，`max_motion_length = 60`，`max_joints = 71`，`feature_len = 12`。
  - `ground_motion_height = true`，`realign_feature = true`。
  - **`use_dataset_stats = false`**：`dataset_stats.npy` 中 `truebones`/`mixamo`/`objaverse` 三组数值完全相同（全局合并池）。
- `XBot52` `cond.npy` 核对：
  - `y_min = -5.55e-17`（已精确接地，`LeftToe/RightToe y = 0.0`），`Hips.y = 0.8752`。
- **帧数对应关系**：
  - `compute_unimate_motion_feats` 输入 `T` 帧姿态 → 输出 `T - 1` 帧特征（特征帧 `t` 保存姿态 `t` 的位置/旋转及 `t→t+1` 的速度）。
  - 60 帧特征对应 61 帧输入姿态；解码输出 60 帧姿态（最后一帧 XZ 积分用到 `feat[0..58]` 的速度，`feat[59]` 的速度不会被积分进 60 帧输出）。

---

## 五、当前 `Box2UniMate_A` 与官方实现的差异及根因总结

### 已确认的问题（100% 代码实证）

1. **【主根因】位置通道与旋转解码完全解耦（历史 A0 掩码错误）**
   - `Box2UniMate_A` 只锁定了 `mask[0, end_effector, 0:3, :]`（`RIFKE_pos`）。
   - `recover_unimate_anim_from_rot` 只读取 `data[:, :, 3:9]`（6D 旋转）并通过固定骨长做 FK，**完全不读取非根 `0:3` 位置通道**。
   - 因此采样器可以把被锁的 `RIC` 通道精确钉死到 `0.0000` 误差，同时让无约束的肩/肘/髋/膝旋转子槽自由漂移，导致最终 `FK` 位置跑偏 `0.33–0.75 BU`！
2. **【第二根因】HML 父→子槽位重排导致骨盆（Hips）旋转完全未受约束**
   - `Box2UniMate_A` 锁定了 `mask[0, 0, [1,3,4,5,6,7,8], :]`，意图锁住骨盆姿态与朝向；
   - 但 `hml_rotations_to_bvh_quaternions`（第 255–257 行）**忽略 `slot 0` 的 `3:9` 朝向**，实际从 `1:Spine`, `2:RightUpLeg`, `3:LeftUpLeg` 的 `3:9` 子槽恢复 `bvh[0]`！未锁这三个子槽导致骨盆可以任意俯仰/翻滚。
3. **【官方接口 vs 自定义掩码粒度】**
   - 官方 `--inbetween` 使用 `(B, 1, 1, T)`（锁整帧全部 52 骨×12 维）；
   - 官方 `--motion_edit` 使用 `(B, J, 1, 1)`（锁整段指定关节×12 维）；
   - `inbetween_sample_ode` 本身支持任意可广播到 `(B, J, D, T)` 的掩码（官方注释第 132–135 行明确声明），因此 A0–A5 细粒度通道掩码是**原生采样器完全兼容的用法**，无需修改模型权重或采样算法。
4. **【潜在细节发现，待 U0 实测验证】**
   - `recover_unimate_anim_from_rot`（第 420 行）将 `orients=r_rot_quat` 写入返回的 `Animation`，而 `fk_global_positions`（第 388 行）与特征提取使用 `orients=Quaternions.id(0)`。在首帧朝向为单位四元数且无转向的动作（S01–S07）上二者一致；在含根节点转向的 **S08** 上将由 U0 严格核验是否存在偏差。

### 待本轮实验验证的假设

- **H1（U0 回环）**：编码 → 归一化 → 反归一化 → 解码 → FK 在无采样条件下误差是否 `<1e-4 BU` 与 `<0.1°`？
- **H2（U1 全锁）**：全帧全关节全通道锁定时，采样输出是否精确还原参考动画、且跨 seed 完全一致？
- **H3（A1 vs A2 vs A3 vs A4 vs A5）**：
  - 仅加满位置（A1）能否修复 FK 姿态？预计**不能**。
  - 锁定**正确 HML 旋转子槽**（A2/A3/A4）能否将 Dense 单窗 `FK RMS` 压到 **`< 0.05 BU`**？
  - 叠加非目标关节姿态约束（A5）能否彻底消除 `standing-idle` 的虚假摆臂与非目标肢体误动？
- **H4（Sparse vs 插值）**：相同稀疏关键帧下，修复旋转锁后的 UniMate Sparse（A3/A5）在未知中间帧上是否能追平或超过 SLERP（M6）/ PCHIP（M7）？
