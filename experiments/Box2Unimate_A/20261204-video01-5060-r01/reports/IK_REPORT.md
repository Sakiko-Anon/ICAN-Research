# M2 REPORT — BBox-to-Skeleton Mapping 与 Two-Bone IK

- 生成时间：2026-12-04 22:31:48 Beijing time (Asia/Shanghai, UTC+8)
- 实验目录：`/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01`
- 本阶段耗时：22.7 s
- 原始 DancingBox / UniMate 工作区、权重与已有实验结果未被修改。本阶段只读 `cond.npy` 与 `annotation_reviewed.json`。

## 1. 验收条款

| 条款 | 结论 | 说明 |
|---|---|---|
| 骨骼长度不随时间变化 | 是 | 各关节相对 rest offset 的最大绝对偏差见下；FK 使用官方 `offsets` + `Animation.positions_global` |
| 关节没有明显反向翻转 | 是 | 操作臂局部旋转相邻帧 >60° 次数见第 5 节 |
| Wrist 轨迹与有效 BBox 约束基本一致 | 是 | 相对估计目标的中位误差 0.0031，最大 0.0515；不可达帧比例 0.221 |
| 原始数据与 IK 推断可以区分 | 是 | `observed_mask` / `inferred_mask` / `prior_mask`；肘与腕不得称为 MoCap 观测 |

骨长最大偏差：
```json
{
  "Spine1_M": 8.136619156218217e-11,
  "Hip_L": 7.224494613655708e-11,
  "Hip_R": 7.030501181226612e-11,
  "Spine2_M": 8.136613605103094e-11,
  "Knee_L": 4.176565204794258e-10,
  "Knee_R": 1.5299809530411324e-08,
  "Chest_M": 8.136627482890901e-11,
  "Ankle_L": 3.5574543311156503e-10,
  "Ankle_R": 1.5856549573367573e-08,
  "Scapula_R": 1.7649344485892726e-10,
  "Scapula_L": 1.5290609056695104e-10,
  "Neck_M": 2.2136928401472744e-10,
  "Toes_L": 1.7972209831462749e-09,
  "Toes_R": 2.1782902426270567e-09,
  "Shoulder_R": 6.370719229931154e-10,
  "Shoulder_L": 2.208066229858474e-09,
  "Head_M": 2.246056118870854e-11,
  "Elbow_R": 1.684682282565575e-09,
  "Elbow_L": 1.2459205195325396e-08,
  "Wrist_R": 1.3639804008480638e-09,
  "Wrist_L": 1.1644708863833841e-08
}
```

## 2. 目标骨架与语义映射

关节顺序以官方 `cond.npy` 的 `joint_names` 为准，**不是** `annotation_reviewed.json` 里的 index 顺序（两套顺序不同，混用会接错父子）。

- Facing pair（已审）：`Shoulder_R` / `Shoulder_L`。T-pose 中 Hip_L 与 Shoulder_L 在 +X，角色左侧与 M1 目标系一致。
- 左右依据人偶自身坐标系，不用画面左右（背面拍摄时画面右侧是角色左侧）。
- 操作手臂：角色左臂 `Scapula_L → Shoulder_L → Elbow_L → Wrist_L`。
- 躯干：Hips / Spine / Chest 对应躯干 BBox；本轮脊柱局部旋转保持 T-pose（prior），根节点 XZ 跟随缩放后的躯干中心，Y 锁定官方髋高（双脚初始站立）。
- 双腿与未操作（右）臂：全程保持 T-pose 初始站立 / 初始姿态（prior）。

完整映射见 `intermediate/m2/skeleton_mapping.json`。

## 3. 尺度（估计，不是公制标定）

M1 目标系是相对尺度。官方骨架骨长必须保持不变（M3 要用同一套 `offsets`）。因此把 BBox / 跟踪点约束相似变换到骨架单位，而不是缩放骨架。

若干候选（全部实测）不一致：以躯干高度推出会得到约 2.2 的尺度，而以臂长 / 初始躯干-臂间距会得到约 0.5。高度尺度会把腕目标拉到远超 `Lu+Lf` 的范围；同时官方臂 BBox 长轴 0.806 已在 M0/M1 被说明是参考帧 PCA 刚体框，不能当成已核实的解剖臂长。躯干中心高度在 371 帧内几乎不变（span 约 0.007），锁定官方髋高**不会抹掉一段实测的躯干起伏**。

第一轮曾采用 s≈1.061（t0 点云跨度与躯干-臂间距的平均）。IK 后 **371/371 帧不可达**（腕目标相对肩的中位距离约 0.86，可达只有 0.40）。原因已核验：该尺度只看了 t0 静态尺寸，忽略了臂中心在目标系里约 0.75 的行程；并且经近似 R_desk 变换的 Pi3 点与官方 BBox 中心不一致（目标相对中心平均偏离 0.65），不宜作为主腕目标。该次结果保留在 `intermediate/m2/attempt1_s1p06/`，不算作被抹掉的失败。

修订后采用 **s = 0.496558**（来源：s_skel_arm_over_bbox_long_extent_and_t0_midarm_model），平移 tvec 使初始躯干中心对准 T-pose 中躯干中点。第二轮曾把腕设为 2C-S（中点模型），因 t0 的 |C-S| 已大于半臂长，357/371 帧仍然不可达，该次保留在 attempt2。第三轮改用 Clean 臂中心作为粗糙的腕/远端代理（估计，不是关节观测）。高抬或残差跳变仍可能超出 Lu+Lf，夹紧帧会计数，不丢弃。备选候选全部写入 skeleton_mapping.json。

```json
{
  "s_height_midtorso_over_torsoY0": 2.214014530470262,
  "s_rootY_over_torsoY0": 1.96595248881168,
  "s_skel_arm_over_bbox_long_extent": 0.496558285189238,
  "s_midtorso_midarm_sep": 0.9180381289478506,
  "torso_Y0_target": 0.4515536994866652,
  "torso_Y_span_target": 0.0074834558239421645,
  "arm_center_span_target": [
    0.7409356166317884,
    0.7468621040525054,
    0.6111024476103756
  ],
  "skel_arm_shoulder_to_wrist": 0.400223017799623,
  "bbox_long_extent": 0.8059940388409758,
  "sep0_target": 0.2702061158119868,
  "sep_skel_midtorso_midarm": 0.24805951699030257,
  "s_skel_arm_over_arm_points_pca_span": 1.2047589699273327,
  "s_attempt1_abandoned": 1.0613985494375917,
  "s_attempt1_source": "mean(s_points, s_midtorso_midarm_sep)",
  "s_attempt1_unreachable_fraction": 1.0,
  "s_used": 0.496558285189238,
  "s_used_source": "s_skel_arm_over_bbox_long_extent_and_t0_midarm_model",
  "revision_note": "First M2 run with s=1.061 left all 371 frames unreachable. Scale was revised to the arm-extent / mid-arm t0 model (~0.497). Attempt-1 flags are kept under intermediate/m2/attempt1_s1p06/.",
  "tvec": [
    -1.384501753096235e-08,
    0.7755237212631239,
    0.0033388019179631852
  ]
}
```

## 4. 腕目标与两段 IK

约束优先级（第三轮）：腕目标使用与躯干同坐标系的 Clean 臂中心作为粗糙远端代理；2C-S 中点延伸已验证会普遍超限故不采用；Pi3 点因与官方框不一致不作主约束。腕不是关节观测；**肘由解析 Two-Bone IK 推断，不是 MoCap 观测。**

- 上臂长 0.217779，前臂长 0.182583，固定。
- Pole 偏向角色后方（−Z）并略向下，且与上一帧肘位置混合以保持连续。
- 超出可达范围时夹紧到 `Lu+Lf`，该帧记 `unreachable`，并记录 reach error。不通过缩短骨长或改种子来掩盖。
- Shoulder_L / Elbow_L 的局部旋转用 from-to swing（骨轴转角未从观测恢复，保持无额外扭转）；随后对这两关节做 σ=1 的四元数轻度平滑，属于 IK 后处理，不是 Raw 轨迹。

- 腕目标来源计数：{'clean_arm_center_proxy': 371}
- 不可达帧：82/371，最大 reach error 0.0514。
- IK 腕与目标：mean 0.0102，median 0.0031，max 0.0515。

## 5. 旋转连续性

```json
{
  "Shoulder_L": {
    "max_deg": 16.977838199866227,
    "n_gt_30": 0,
    "n_gt_60": 0,
    "frames_gt_60": []
  },
  "Elbow_L": {
    "max_deg": 22.887667626714013,
    "n_gt_30": 0,
    "n_gt_60": 0,
    "frames_gt_60": []
  },
  "Wrist_L": {
    "max_deg": 0.0,
    "n_gt_30": 0,
    "n_gt_60": 0,
    "frames_gt_60": []
  },
  "Root_M": {
    "max_deg": 0.0,
    "n_gt_30": 0,
    "n_gt_60": 0,
    "frames_gt_60": []
  }
}
```

## 6. 产物

- `intermediate/m2/ik_motion.npz`（global_positions, local_rotations WXYZ 且**未经** `compute_rots_from_tpos` rebase，M3 再按官方流程处理）
- `intermediate/m2/skeleton_mapping.json`、`ik_flags.json`
- `visualizations/m2_ik_skeleton.mp4`（或回退 gif）
- `visualizations/m2_ik_keyframes.png` 及 `m2_ik_frame_*.png`
- `visualizations/m2_ik_arm_xy.png`、`m2_ik_arm_xz.png`、`m2_wrist_timeseries.png`、`m2_wrist_error.png`
- `reports/IK_REPORT.md`（本文件）
- 目标模型蒙皮动画：目标模型蒙皮动画未在本阶段生成：优先交付 IK 骨架 MP4 与关键帧。unimate 环境内有 bpy 4.0 模块、但无 blender 可执行文件。完整 FBX/GLB 蒙皮导出按任务书属于 M6，将在 M6 尝试（只写实验目录，不改原始资产）。

## 7. 事实 / 估计 / 未测

- **事实**：官方 22 关节顺序与父子、T-pose FK 对齐误差、骨长是否恒定、腕误差与不可达帧计数、源工作区未改。
- **估计**：相似变换尺度与平移、腕目标（点云远端或 BBox 远端）、肘位置、肩/肘扭转、轻度四元数平滑。
- **假设**：角色左臂为操作臂；站立朝向保持 T-pose 的 +Z；`R_desk` 仍是近似。
- **未声称**：公制标定；肘/腕为直接观测；蒙皮模型动画已在本阶段完成。

## 8. 阶段状态：PASS

