# M1 REPORT — BBox Geometry, Raw/Clean, 30 FPS

- 生成时间：2026-12-04 22:17:29 Beijing time (Asia/Shanghai, UTC+8)
- 实验目录：`/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01`
- 本阶段耗时：1.6 s
- 原始 `bboxs.npy` / DancingBox / UniMate 工作区未被修改。
- 原始异常轨迹保留在 Raw 中，尤其是左臂 mocap 147 的 1.126738 跳变。Clean 中的替换被明确标为估计，不是观测。

## 1. 验收条款

| 条款 | 结论 | 说明 |
|---|---|---|
| 输出 371 帧（须以实测为准） | 是 | 实测 30 FPS 帧数 = 371；MoCap = 186；间隔 = 2 |
| 原始有效采样点在重采样中保留 | 是 | Raw 30 FPS 在对应 processed 帧上与 Raw 186 的最大误差见下表 |
| 不存在旋转突然翻转 | 是 | Clean 30 FPS 相邻帧 >60° 的次数见第 5 节 |
| 所有异常保留诊断 | 是 | Raw 跳变清单 + Hampel/可见性/与质心分歧/估计替换帧列表 |
| 原始 186 观测未被改写 | 是 | 读取前后 `bboxs.npy` 字节级比较 |

### 原始采样保留误差

```json
{
  "0": {
    "n_checked": 186,
    "max_err": 0.0,
    "all_lt_1e-12": true
  },
  "clean_0": {
    "n_checked": 183,
    "max_err": 0.0,
    "all_lt_1e-12": true
  },
  "1": {
    "n_checked": 186,
    "max_err": 0.0,
    "all_lt_1e-12": true
  },
  "clean_1": {
    "n_checked": 186,
    "max_err": 0.0,
    "all_lt_1e-12": true
  }
}
```

## 2. 几何提取（官方角点约定）

沿用 `pcds2bboxs.BoundingBox.corners()` 的 offs 排列恢复 center / extent / rotation。四元数为 WXYZ，并做了相邻帧符号连续性（只改派生数组，不改官方 corners）。

- BBox 0（Label 1）extent 是否恒定（atol 1e-8）：True，ref=[0.31781735172014897, 0.16159886614397007, 0.09485144284519015]
  四元数符号翻转次数（连续性修复）：0
- BBox 1（Label 2）extent 是否恒定（atol 1e-8）：True，ref=[0.8059940388409758, 0.28277310523855764, 0.10318145362730467]
  四元数符号翻转次数（连续性修复）：1

置信度使用对应 Label 的 2D visibility 比例，不是官方文件里现成的 confidence 通道（官方 bbox 没有单独写出 per-frame confidence）。

## 3. Raw 异常（未平滑）

左臂（bbox1 / label2）并非只有 mocap 147 一处大步长。Raw 中步长 >0.2 的帧数见 jump_records。最大步长仍为 mocap 147 的 1.126738，且 `looks_like_isolated_spike=false`（146 与 148 之间距离仍约 1.14）。可见性在该帧附近很低。跟踪点旋转质心也有约 0.45 的步长，但小于 BBox 中心步长。

另外在可见性回升到约 0.93 的 mocap 167，BBox 中心仍有约 0.48 的跳变，而跟踪点质心几乎不动。这支持（假设）官方参考框被 Kabsch 刚体搬运时，长轴约 0.81 的臂框中心会因姿态估计变化而大幅摆动，不等于当前点云质心。

```json
[
  {
    "bbox_index": 0,
    "mapped_label": 1,
    "max_step": 0.022448674934252424,
    "mocap_frame": 173,
    "processed_frame": 346,
    "timestamp_seconds": 11.533333333,
    "visibility": 1.0,
    "center": [
      0.2684837501274291,
      -0.06401770812400862,
      0.09385682979683113
    ],
    "n_steps_gt_0_2": 0,
    "n_steps_gt_0_4": 0,
    "step_around_skip_mid": 0.021160127092251353,
    "looks_like_isolated_spike": false,
    "tpc_rot_step": 0.018837546003966768,
    "bbox_minus_tpc_rot": 0.016203614073776608
  },
  {
    "bbox_index": 1,
    "mapped_label": 2,
    "max_step": 1.1267384463640557,
    "mocap_frame": 147,
    "processed_frame": 294,
    "timestamp_seconds": 9.8,
    "visibility": 0.136986301369863,
    "center": [
      -0.27150169093690774,
      0.04890832064371961,
      0.3683381710870175
    ],
    "n_steps_gt_0_2": 24,
    "n_steps_gt_0_4": 9,
    "step_around_skip_mid": 1.1422754118475733,
    "looks_like_isolated_spike": false,
    "tpc_rot_step": 0.45050885296666515,
    "bbox_minus_tpc_rot": 0.48087334513147173
  }
]
```

## 4. Clean 策略（估计不得冒充观测）

- Raw 完整保留：`intermediate/m1/bbox_motion_raw_186.npz` 与 `bbox_motion_raw_30fps.npz`。
- Hampel（窗口 11，3σ）检测官方中心离群点。
- 左臂在可见性 < 0.25 且 |bbox中心 - tpc_rot| > 0.25 时同样视为不可靠。
- 对这些不可靠帧：若 `tpc_rot` 有限，则 Clean **中心改用跟踪点质心**。这是估计，不是官方 BBox 观测，帧号见 `clean_flags.json` 的 `center_from_tpc`。
- 剩余短缺失（≤3 个 MoCap 帧）才线性插值；更长间隙若无质心依据则不编造。
- 在仍有效/已估计的帧上做 σ=1.0 的轻度高斯平滑。旋转用四元数加权平均后单位化，并保持符号连续。
- 躯干几乎稳定，主要是 Hampel + 轻度平滑。

- Part 0: Hampel 24 帧，lowvis_disagree 0，中心改用 tpc 0，中心插值 21，旋转插值 0；Clean 最大中心步长 0.0105，最大角步长 12.80°。
- Part 1: Hampel 22 帧，lowvis_disagree 30，中心改用 tpc 45，中心插值 0，旋转插值 4；Clean 最大中心步长 0.2393，最大角步长 68.61°。

## 5. 坐标统一 T_world_to_target

官方 `bboxs.npy` 已处于 `pcds2bboxs.py` 的桌面对齐尝试（+Y 朝上）。本阶段在此基础上建立目标系，而不是假装做了新的公制标定。

- Up：沿用官方 +Y，并用初始躯干 PCA 轴与 +Y 的点积核验。
- Ground：median_Y_of_desk_tracked_points_rotated_by_approx_R_desk，Y=-0.5152556729574438（数据单位）。
- Forward：**不用**整段运动方向（本实验主要是单侧抬臂）。用初始帧躯干中心到左臂中心的水平偏移，令左臂在目标系 +X（角色左侧），+Z 为面向。
- Origin：初始躯干中心投影到地平面后再变换。
- Scale：1.0 相对尺度。没有棋盘格方格实测尺寸，**不能声称完成真实公制相机标定**。
- 核验：t_ref=0 时，目标系中 臂-躯干 = [0.4086, -0.1587, -0.0]（期望 +X）。

```json
{
  "R": [
    [
      0.4814085599037249,
      -0.0,
      0.8764963197010136
    ],
    [
      0.0,
      1.0,
      0.0
    ],
    [
      -0.8764963197010138,
      0.0,
      0.481408559903725
    ]
  ],
  "t": [
    -0.20264787311060456,
    0.5152556729574438,
    0.1917068292032291
  ],
  "homogeneous": [
    [
      0.4814085599037249,
      -0.0,
      0.8764963197010136,
      -0.20264787311060456
    ],
    [
      0.0,
      1.0,
      0.0,
      0.5152556729574438
    ],
    [
      -0.8764963197010138,
      0.0,
      0.481408559903725,
      0.1917068292032291
    ],
    [
      0.0,
      0.0,
      0.0,
      1.0
    ]
  ],
  "t_ref_mocap_frame": 0,
  "up_source": "official_desk_aligned_+Y_verified_against_torso_PCA",
  "torso_pca_axis_abs_dot_Y": [
    0.9935566404334893,
    0.011083221005577746,
    0.11279345930797306
  ],
  "torso_up_axis_index": 0,
  "ground_Y_source": "median_Y_of_desk_tracked_points_rotated_by_approx_R_desk",
  "ground_Y_source_units": -0.5152556729574438,
  "facing_source": "initial_torso_and_left_arm_offset_at_t_ref; NOT whole-sequence motion direction",
  "target_convention": "+X = character left (moving arm side), +Y = up, +Z = forward",
  "origin": "initial torso center projected to ground plane (Y=ground), then mapped",
  "scale": 1.0,
  "scale_note": "Relative only. No measured checkerboard square size was found. Do not claim metric camera calibration. Official pcds2bboxs comments use metres, but that is not independently verified.",
  "arm_minus_torso_in_target_at_t_ref": [
    0.40860037764320156,
    -0.1586633518579283,
    -1.8146911339750762e-17
  ],
  "R_desk_from_tracks_is_approximate": true,
  "bboxs_already_in_official_desk_Y_up_frame": true
}
```

## 6. 30 FPS 重采样

- 根据实际 `mocap_frame_mapping.csv`，间隔 = 2，从 186 帧重建 371 帧。
- 中心线性插值，旋转 Quaternion SLERP，尺寸线性插值。
- 对应 MoCap 的 processed 帧写入原始/Clean 采样值本身，不修改 186 个官方观测。
- 下游默认使用 Clean 的 `bbox_motion_30fps.npz`（目标坐标系）。Raw 重采样单独保存以便对照。

Clean 30 FPS 相邻姿态角步长：
```json
{
  "0": {
    "max_deg": 6.402344746697856,
    "n_gt_30deg": 0,
    "n_gt_60deg": 0,
    "frames_gt_60": []
  },
  "1": {
    "max_deg": 34.303387267782426,
    "n_gt_30deg": 2,
    "n_gt_60deg": 0,
    "frames_gt_60": []
  }
}
```

## 7. 产物

- `intermediate/m1/bbox_motion_raw_186.npz`
- `intermediate/m1/bbox_motion_clean_186.npz`
- `intermediate/m1/bbox_motion_30fps.npz`（Clean，目标系，下游默认）
- `intermediate/m1/bbox_motion_raw_30fps.npz`
- `intermediate/m1/T_world_to_target.npz` / `T_world_to_target.json`
- `intermediate/m1/clean_flags.json`、`m1_manifest.json`
- `visualizations/m1_raw_clean_centers.png`、`m1_raw_clean_steps.png`、`m1_visibility_disagree_conf.png`、`m1_30fps_target_paths.png`、`m1_30fps_centers.png`
- `reports/M1_REPORT.md`（本文件）
- `logs/m1_geometry.log`、`logs/m1_status.json`

## 8. 事实 / 假设 / 未测

- **事实**：官方角点几何、Raw 跳变数值、可见性、extent 恒定、30 FPS 帧数、原始采样在重采样中的数值保留、源文件未改。
- **估计**：Clean 中用跟踪点质心替换的臂中心；轻度平滑后的轨迹；`R_desk` 仍是 M0 的近似。
- **假设**：大跳变主要来自 Kabsch 搬运参考框而非等量的真实点云平移（与 M0 一致，仍非唯一因果）。
- **未声称**：公制相机标定；Clean 等于真实运动。

## 9. 阶段状态：PASS

