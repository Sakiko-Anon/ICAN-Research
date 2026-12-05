# M3 REPORT — UniMate Motion Feature Adapter 与 Feature Round-trip

- 生成时间：2026-12-04 22:43:27 Beijing time (Asia/Shanghai, UTC+8)
- 实验目录：`/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01`
- 本阶段耗时：8.4 s
- 原始 DancingBox / UniMate 工作区、权重与已有实验结果未被修改。只读官方函数与 `dataset_stats.npy` / `cond.npy`。
M0–M2 保留原有产物。腕为 Clean 臂中心估计代理，肘为双骨 IK 推断。
尺度估计为 0.496558285，未采用身高尺度估计 2.21401453。82/371 帧超过 Lu+Lf 后夹紧，最大 reach error 0.0514193294，所有 M2 位姿均保留。
本阶段无蒙皮预览，Blender 缺失作为 M6 残留。

## 1. 验收 / 门控

| 条款 | 结论 | 说明 |
|---|---|---|
| 特征形状 (370, 22, 12) 以实测为准 | 是 | 实测 (370, 22, 12)；位姿帧 371，特征帧 = 位姿−1 |
| 官方 `_validate_motion`（RIC 与 FK 恢复，tol=0.0001） | 通过 | ok |
| RIC 分量绝对最大误差 | 2.77556e-17 | 官方比较的是逐分量 abs，不是欧氏距离 |
| FK  分量绝对最大误差 | 2.1468e-08 | 同上 |
| 归一化可逆 | 1.110e-16 | 官方 `apply_normalization` 的代数逆 |
| **M3 阶段状态** | **PASS** | 本次仅执行 CPU 特征门控 |

## 2. 特征提取（官方实现，未自写特征定义）

流程与训练数据加载器一致：

1. 由 M2 的局部旋转（WXYZ，T-pose 空间）和官方 `offsets` 构造 `Animation`，FK 与存盘全局坐标对齐。
2. **全序列一次** canonicalization（官方 `canonicalize_anim`，见第 3 节）。
3. `get_root_facing_quat`（官方 `data_process.utils.skeleton`）在已对齐序列上按帧计算，face pair 为官方 cond 的 Shoulder_R / Shoulder_L。
4. `compute_rots_from_tpos` 把局部旋转变到 T-pose 相对表示。
5. `compute_unimate_motion_feats` 得到每关节 12D：RIFKE(3) + 6D rot(6) + local vel(3)，形状 (T−1, J, 12)。

不能把 371 个位姿帧和 370 个特征帧当成同一长度。

## 3. 全序列 Canonicalization

只做一次，不对每个 60 帧窗口重定 Facing 或 Root Origin。官方步骤：`align_initial_facing` → `align_root_xz_to_origin` → 缩放 → `align_root_to_ground`。

- **Facing +Z**：用官方 face pair（角色坐标系，不是画面左右）把第 0 帧朝向旋到 +Z，并将该旋转应用到整段根节点。
- **Root XZ**：用官方函数把整段相对这一次算出的初始 XZ 原点平移，不按窗口重新累计。
- **Scale：传入 scale_factor=1.0**。M2 已使用官方 cond 的 `offsets` / T-pose 单位。若再按直径缩放到 2.0，或再次乘上 cond 里已经用过的 0.956，会改变模型期望的骨长。这一点已写入 `feature_statistics.json`。
- **Ground**：官方 `align_root_to_ground` 对整段做一次。
- 每帧的 `root_facing_quat` 是特征表示所需，不是“每个窗口重新定义面向”。

```json
{
  "steps": "align_initial_facing -> align_root_xz_to_origin -> scale_factor=1.0 -> align_root_to_ground, once on all pose frames",
  "face_joint_idxs": [
    15,
    16
  ],
  "face_joint_names": [
    "Shoulder_R",
    "Shoulder_L"
  ],
  "body_axis": false,
  "root_pose_init_xz": [
    0.0,
    0.0,
    0.0
  ],
  "ground_height": -6.938893903907228e-17,
  "scale_factor_applied": 1.0,
  "cond_scale_factor_not_reapplied": 0.956049069032627,
  "reason_scale_1": "IK already uses official cond offsets / tpos units. Re-fitting diameter or re-applying 0.956 would change bone lengths."
}
```

## 4. 归一化（官方 Mean / Std）

- 文件：`outputs/unimate_uniml3d_f60_v3/dataset_stats.npy`
- 资产 `stats_dataset`/`profile` 请求值：`general`
- 解析键：`objaverse`（STATS_FALLBACK['general']）。官方 `STATS_FALLBACK['general']='objaverse'`。实测 truebones / mixamo / objaverse 四组数组完全相同。
- 根关节用 `mean_root`/`std_root`，其余关节用 `mean_local`/`std_local`，经官方 `apply_normalization`：`(x-mean)/std`。
- **禁止**用当前 370 帧重算统计量。未重算。
- 反归一化最大误差：1.110e-16

## 5. Feature Round-trip 与失配诊断

原 runner（北京时间 2026-12-04 22:38:43–22:38:54，exit=1）记录了 RIC 2.776e-17、FK 1.195、FK 骨长误差约 1.7e-16 和朝向偏差 169.4°。本次用同一组特征和 canonical GT 复现原 FK 偏差。

RIC 用逐帧 facing 四元数的逆变换还原 RIFKE 坐标，累积由目标帧 facing 解码的根 XZ 速度，并从根位置通道取 Y。该路径独立于骨架 offsets 与非根 6D 旋转。原 FK 解出的根轨迹和骨长仍吻合，因为根轨迹沿用同一积分，错误的骨向量保留了长度。

训练 loader 的 `_precompute_object_type_meta` 用 `offsets_from_positions(condition['tpos'], parents)`，其中 `tpos` 来自 `cond['tpos_first_frame']`。该偏移等价于保存的 `cond['tpos_offsets']`，其非根向量是在全局 T-pose 方向上用子减父得到的。原脚本却用 M2 raw BVH 父局部 offsets 进行 FK，这些向量只适用于 raw BVH 局部旋转。本次保留 raw offsets 构造 canonical GT，恢复时改用 T-pose offsets。官方推理后处理 `build_anim_from_npy` 同样使用 `tpos_offsets`，且在恢复之后才为导出做逆缩放。

官方 `compute_rots_from_tpos` 取消 T-pose 局部旋转并按累计父级 T-pose 方向换基。HML 6D 用子节点槽存父旋转，根槽存 world→+Z 的 facing。官方逆 HML 忽略根槽的 facing 来构造 FK 旋转，从根的直接子节点恢复根旋转，合并同父副本并让叶关节保持单位旋转。两条旋转恢复路径均输入同一未归一化特征，使用原 BVH 拓扑与 T-pose offsets，且无需再施加 facing 或再做 HML 重排。`positions_global(recover_unimate_anim_from_rot(...))` 直接与位置 FK 交叉核验。

```json
{
  "derived_vs_cond_tpos_offsets_max": 0.0,
  "derived_vs_raw_non_root_offsets_max": 0.4052148865229153,
  "raw_offset_fk_component_max": 1.195001197711627,
  "raw_offset_fk_euclidean_max": 1.3790513774696158
}
```

```text
IK Motion (canonical 371 poses)
    → official feature extraction (370 x 22 x 12)
    → recover_unimate_joint_pos_from_ric
    → recover_unimate_joint_pos_from_rot / recover_unimate_anim_from_rot
    → compare to canonical poses 0..369
```

最后一帧位姿不进入特征（速度通道需要下一帧），与官方加载器一致。

位置（欧氏，skeleton units）与官方逐分量 abs 最大值：

```json
{
  "official_validate": {
    "valid": true,
    "reason": "",
    "tol": 0.0001
  },
  "ric_vs_gt": {
    "max": 2.7755575615628914e-17,
    "mean": 1.1628820920355476e-18,
    "median": 0.0,
    "max_component": 2.7755575615628914e-17,
    "worst_joints": [
      {
        "joint": "Wrist_L",
        "index": 21,
        "mean": 1.0420061960428254e-18,
        "max": 2.7755575615628914e-17
      },
      {
        "joint": "Elbow_L",
        "index": 19,
        "mean": 1.2987180384242194e-18,
        "max": 1.962615573354719e-17
      },
      {
        "joint": "Toes_R",
        "index": 14,
        "mean": 1.895340024233612e-18,
        "max": 1.5515838457795457e-17
      },
      {
        "joint": "Knee_L",
        "index": 5,
        "mean": 5.3655068187557605e-18,
        "max": 1.3877787807814457e-17
      },
      {
        "joint": "Ankle_L",
        "index": 8,
        "mean": 6.751356230828655e-19,
        "max": 1.3877787807814457e-17
      },
      {
        "joint": "Shoulder_R",
        "index": 15,
        "mean": 1.0127034346242983e-18,
        "max": 1.3877787807814457e-17
      },
      {
        "joint": "Shoulder_L",
        "index": 16,
        "mean": 8.6267329616143925e-19,
        "max": 1.3877787807814457e-17
      },
      {
        "joint": "Toes_L",
        "index": 13,
        "mean": 5.6625336082424424e-18,
        "max": 9.813077866773595e-18
      }
    ]
  },
  "fk_vs_gt": {
    "max": 2.6168890334671673e-08,
    "mean": 1.3818230518793945e-09,
    "median": 2.7755575615628914e-17,
    "max_component": 2.1468009786529407e-08,
    "worst_joints": [
      {
        "joint": "Wrist_L",
        "index": 21,
        "mean": 1.8539575438687353e-08,
        "max": 2.6168890334671673e-08
      },
      {
        "joint": "Elbow_L",
        "index": 19,
        "mean": 1.1860531209455166e-08,
        "max": 1.42976834460306e-08
      },
      {
        "joint": "Toes_L",
        "index": 13,
        "mean": 6.623830613135224e-17,
        "max": 7.632783294297951e-17
      },
      {
        "joint": "Wrist_R",
        "index": 20,
        "mean": 4.3365475623263635e-17,
        "max": 6.938893903907228e-17
      },
      {
        "joint": "Elbow_R",
        "index": 18,
        "mean": 2.4925996521176657e-17,
        "max": 5.721958498152797e-17
      },
      {
        "joint": "Ankle_L",
        "index": 8,
        "mean": 4.6865664502335575e-17,
        "max": 5.551115123125783e-17
      },
      {
        "joint": "Head_M",
        "index": 17,
        "mean": 4.013304944462075e-17,
        "max": 4.862063511799957e-17
      },
      {
        "joint": "Shoulder_R",
        "index": 15,
        "mean": 3.8143541387221645e-17,
        "max": 4.718958039861916e-17
      }
    ]
  },
  "ric_vs_fk": {
    "max": 2.6168890334671673e-08,
    "mean": 1.3818230520334238e-09,
    "median": 2.7755575615628914e-17,
    "max_component": 2.1468009786529407e-08,
    "worst_joints": [
      {
        "joint": "Wrist_L",
        "index": 21,
        "mean": 1.853957543853486e-08,
        "max": 2.6168890334671673e-08
      },
      {
        "joint": "Elbow_L",
        "index": 19,
        "mean": 1.1860531209480784e-08,
        "max": 1.42976834460306e-08
      },
      {
        "joint": "Toes_L",
        "index": 13,
        "mean": 6.742979247887813e-17,
        "max": 8.326672684688674e-17
      },
      {
        "joint": "Wrist_R",
        "index": 20,
        "mean": 4.317449536695292e-17,
        "max": 6.938893903907228e-17
      },
      {
        "joint": "Elbow_R",
        "index": 18,
        "mean": 2.5099354668393154e-17,
        "max": 5.721958498152797e-17
      },
      {
        "joint": "Ankle_L",
        "index": 8,
        "mean": 4.6869291342211174e-17,
        "max": 5.594315114139762e-17
      },
      {
        "joint": "Toes_R",
        "index": 14,
        "mean": 4.573400935446953e-17,
        "max": 5.1925927263190304e-17
      },
      {
        "joint": "Head_M",
        "index": 17,
        "mean": 4.067303440979528e-17,
        "max": 4.862063511799957e-17
      }
    ]
  },
  "component_abs_max": {
    "ric": 2.7755575615628914e-17,
    "fk": 2.1468009786529407e-08
  },
  "root": {
    "ric_vs_gt_max": 2.168404344971009e-19,
    "fk_vs_gt_max": 2.168404344971009e-19,
    "ric_vs_fk_max": 0.0
  },
  "bone_lengths": {
    "gt_vs_rest_max": 1.2615662514647852e-08,
    "ric_vs_rest_max": 1.2615662514647852e-08,
    "fk_vs_rest_max": 1.3877787807814457e-16,
    "ric_vs_gt_max": 5.551115123125783e-17,
    "fk_vs_gt_max": 1.2615662570159003e-08
  },
  "facing_deg": {
    "ric_vs_gt_max_deg": 0.0,
    "fk_vs_gt_max_deg": 0.0,
    "ric_vs_gt_mean_deg": 0.0,
    "fk_vs_gt_mean_deg": 0.0,
    "frame0_facing_w": 1.0
  },
  "decoded_root_from_features": {
    "decoded_root_facing_vs_get_root_facing_max_deg": 0.0,
    "decoded_root_pos_vs_gt_max": 2.168404344971009e-19
  },
  "rotations": {
    "nonleaf_joint_count": 17,
    "recovered_vs_rebased_nonleaf_max_deg": 2.4148365394514667e-06,
    "animation_fk_vs_position_fk_component_max": 0.0,
    "animation_fk_vs_gt_component_max": 2.1468009786529407e-08,
    "note": "HML inverse restores BVH joint order; leaves decode to identity."
  }
}
```

## 6. 产物

- `intermediate/m3/motion_features.npy`
- `intermediate/m3/motion_features_normalized.npy`
- `intermediate/m3/feature_statistics.json`
- `intermediate/m3/canonical_motion.npz`、`normalization_arrays.npz`
- `visualizations/m3_roundtrip_trajectories.png`、`m3_roundtrip_error.png`、`m3_roundtrip_per_joint.png`
- `reports/M3_REPORT.md`（本文件）
- `logs/m3_features.log`、`logs/m3_status.json`

## 7. 事实 / 估计 / 未声称

- **事实**：特征形状、官方校验函数返回值、恢复误差、所用 stats 键、源工作区未改。
- **随 M2 带入的估计**：腕代理、肘 IK、相似变换尺度、82 帧夹紧。特征忠实反映这些输入，不是新的观测。
本次结论限于 M3 门控。GPU 推理、nvidia-smi、Smoke Test 和 32 次运行均未启动。

## 8. 阶段状态：PASS


