# M0 AUDIT REPORT — Box2Unimate_A

- 生成时间：2026-12-04 22:05:10 Beijing time (Asia/Shanghai, UTC+8)
- 实验目录：`/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01`
- 本阶段耗时：1250.3 s
- 原则：以下数字全部来自本机实际读取的文件；任务书表格只作对照，不作事实。
- 原始 DancingBox / UniMate 工作区未被修改。

## 1. 验收条款对照

| 条款 | 结论 | 说明 |
|---|---|---|
| BBox 语义已确定 | 是 | 见第 3 节；BBox 索引与 Label 由质心匹配验证，不是默认 BBox 0=躯干。 |
| 原始数组没有被修改 | 是 | 只读取输入并在实验目录写派生文件；输入 SHA256 见 `source_manifest.json`。 |
| 异常帧均有诊断 | 是 | 每个部件的最大中心跳变均有记录，原始轨迹未做平滑。 |
| 两个部件能够跨帧关联 | 是 | 官方流水线按 label 刚体跟踪；bbox↔label 全序列质心匹配支持稳定对应。 |
| 未重跑远端 5090 MoCap | 是 | 未调用 Pi3 / SAM2 / CoTracker3。 |

## 2. 实测输入 vs 任务书预期

| 项目 | 任务书预期 | 实测 | 是否一致 |
|---|---|---|---|
| 原始/处理后帧数（frame_mapping 行数） | 371 | 371 | 是 |
| metadata.frames | 371 | 371 | 是 |
| processed 视频帧数（imageio） | 371 | 371 | 是 |
| 帧率 metadata | 30 FPS | 30.0 | 是 |
| processed 视频 FPS（imageio） | 30 | 30.0 | 是 |
| 时长 metadata | 12.366667 s | 12.366667 | 是 |
| frame_mapping 末帧时间戳 | 12.333333 s（370/30） | 12.333333333 | — |
| MoCap 采样间隔 | 2 | 2 | 是 |
| BBox 帧数 | 186 | 186 | 是 |
| BBox 数组形状 | (186, 2, 8, 3) | (186, 2, 8, 3) | 是 |
| BBox dtype | — | float64 | — |
| Tracking pred | (1, 186, 1353, 2) | [1, 186, 1353, 2] | 是 |
| Tracking visibility | (1, 186, 1353) | [1, 186, 1353] | 是 |

### 视频与图像分辨率（实测）

- `metadata.stored_resolution` = [1920, 1080]，`display_resolution` = [1080, 1920]，`rotation_metadata_degrees` = -90。
- `first_frame.png` 尺寸（宽, 高）= [1080, 1920]。
- `annotation_base.png` 尺寸 = [504, 504]。
- 点击坐标空间：first_frame→annotation_base 的 MAE 为 {'stretch_to_square': 1.8735774755477905, 'letterbox_black': 58.71680450439453, 'center_square_crop': 59.213462829589844}，最接近 `stretch_to_square`（MAE=1.8735774755477905）。**星形点是 `clicks.json` 中的 SAM2 提示点，不是骨骼关节。**
- processed 视频探测：{'path': '/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01/input/processed_h264.mp4', 'exists': True, 'bytes': 19323760, 'plugin': 'imageio-FFMPEG', 'meta_fps': 30.0, 'meta_size': (1080, 1920), 'meta_duration': 12.37, 'meta_nframes': 371, 'first_frame_shape': [1920, 1080, 3], 'last_frame_shape': [1920, 1080, 3], 'meta_keys': ['codec', 'duration', 'ffmpeg_version', 'fps', 'nframes', 'pix_fmt', 'plugin', 'rotate', 'size', 'source_size'], 'counted_frames': 371}

### 数组摘要

```json
[
  {
    "name": "bboxs.npy",
    "shape": [
      186,
      2,
      8,
      3
    ],
    "dtype": "float64",
    "nbytes": 71424,
    "nan": 0,
    "inf": 0,
    "finite_ratio": 1.0,
    "min": -0.8618230760331973,
    "max": 1.3096744459290943,
    "mean": 0.10818449453911323,
    "zero_ratio": 0.0
  },
  {
    "name": "tracks.npy:queries",
    "shape": [
      1,
      1353,
      3
    ],
    "dtype": "float32",
    "nbytes": 16236,
    "nan": 0,
    "inf": 0,
    "finite_ratio": 1.0,
    "min": 0.0,
    "max": 503.0,
    "mean": 227.62256713476225,
    "zero_ratio": 0.3333333333333333
  },
  {
    "name": "tracks.npy:pred_tracks",
    "shape": [
      1,
      186,
      1353,
      2
    ],
    "dtype": "float32",
    "nbytes": 2013264,
    "nan": 0,
    "inf": 0,
    "finite_ratio": 1.0,
    "min": 0.026764530688524246,
    "max": 505.1173400878906,
    "mean": 341.64705069633266,
    "zero_ratio": 0.0
  },
  {
    "name": "tracks.npy:pred_visibility",
    "shape": [
      1,
      186,
      1353
    ],
    "dtype": "bool",
    "nbytes": 251658,
    "note": "non-numeric dtype; skipped numeric stats"
  },
  {
    "name": "tracked_points.npy:label_0",
    "shape": [
      186,
      1084,
      3
    ],
    "dtype": "float32",
    "nbytes": 2419488,
    "nan": 0,
    "inf": 0,
    "finite_ratio": 1.0,
    "min": -0.8981432914733887,
    "max": 0.6821649074554443,
    "mean": -0.15613296182364275,
    "zero_ratio": 0.0
  },
  {
    "name": "tracked_points.npy:label_1",
    "shape": [
      186,
      189,
      3
    ],
    "dtype": "float32",
    "nbytes": 421848,
    "nan": 0,
    "inf": 0,
    "finite_ratio": 1.0,
    "min": -0.48654958605766296,
    "max": 1.3658785820007324,
    "mean": 0.05354913753390412,
    "zero_ratio": 0.0
  },
  {
    "name": "tracked_points.npy:label_2",
    "shape": [
      186,
      73,
      3
    ],
    "dtype": "float32",
    "nbytes": 162936,
    "nan": 0,
    "inf": 0,
    "finite_ratio": 1.0,
    "min": -1.1088613271713257,
    "max": 1.9954867362976074,
    "mean": 0.05135884104976892,
    "zero_ratio": 0.0
  }
]
```

### tracked_points 各 Label 形状（实测）

- Label 0: shape `(186, 1084, 3)`, dtype `float32`
- Label 1: shape `(186, 189, 3)`, dtype `float32`
- Label 2: shape `(186, 73, 3)`, dtype `float32`

## 3. BBox 语义与索引对应（禁止默认 BBox 0 = 躯干）

**已核实的事实（图像 + clicks.json + SAM2 掩膜）：**

- Label 0：桌面 / 桌子平面。annotation_mask_0 的正样本点落在桌面，掩膜覆盖桌面区域（含部分地面噪声）。
- Label 1：躯干（头+胸腹）。annotation_mask_1 为橙色，正样本点沿身体中线。
- Label 2：运动肢体。annotation_mask_2 为绿色，覆盖画面右侧、人偶自身的**左臂**（相机从人偶背面拍摄）。
- 人偶初始姿态：背对相机、面向显示器；双腿站在圆座与金属杆上；左手臂稍后外展。与 `metadata.motion` 一致。

**官方代码路径（`pcds2bboxs.py`，事实是代码文本，不是运行复现）：**

- `part_ids` 来自 `clicks.json` 的键，顺序为 0,1,2。
- 若 0 在 `part_ids` 中，则用 label 0 的预处理点云计算旋转 R，把平面法向对齐到 +Y，应用到所有部件后 **删除 label 0**。
- 因此写入 `bboxs.npy` 的部件顺序应是剩余的 `[1, 2]`，即 bbox 轴 1 的索引 0→Label 1（躯干），索引 1→Label 2（左臂）。
- 该旋转发生在官方脚本的内存中；磁盘上的 `tracked_points.npy` 不会被本实验改写。故 **bbox 坐标系与磁盘 tracked_points 坐标系可能不一致**。

**质心匹配（实测，用于验证而不是假设）：**

未旋转（磁盘 tracked_points 质心 vs bbox 中心）中位距离：

```json
{
  "tag": "raw_tracked_centroids",
  "assignments": {
    "0": 1,
    "1": 2
  },
  "mean_dist": {
    "0": {
      "0": {
        "median": 0.551401859499554,
        "mean": 0.5452038377404033,
        "n": 186
      },
      "1": {
        "median": 0.05935569311372353,
        "mean": 0.05961750025765935,
        "n": 186
      },
      "2": {
        "median": 0.2008807858505083,
        "mean": 0.22161449291699975,
        "n": 186
      }
    },
    "1": {
      "0": {
        "median": 0.730538236310663,
        "mean": 0.689814664226628,
        "n": 186
      },
      "1": {
        "median": 0.5394202484435375,
        "mean": 0.5240257900352483,
        "n": 186
      },
      "2": {
        "median": 0.40476727089902453,
        "mean": 0.4068910438834631,
        "n": 186
      }
    }
  }
}
```

用 label 0 跟踪点近似估计桌面 R 并旋转质心后：

```json
{
  "tag": "desk_rotated_tracked_centroids",
  "assignments": {
    "0": 1,
    "1": 2
  },
  "mean_dist": {
    "0": {
      "0": {
        "median": 0.4999445517951102,
        "mean": 0.4954894885567679,
        "n": 186
      },
      "1": {
        "median": 0.017144401876983136,
        "mean": 0.017234828576673817,
        "n": 186
      },
      "2": {
        "median": 0.199958637029453,
        "mean": 0.2202293676055986,
        "n": 186
      }
    },
    "1": {
      "0": {
        "median": 0.5435526607257806,
        "mean": 0.5478339396473106,
        "n": 186
      },
      "1": {
        "median": 0.5166820798410203,
        "mean": 0.5039801354156606,
        "n": 186
      },
      "2": {
        "median": 0.3593927629794596,
        "mean": 0.3630119547048951,
        "n": 186
      }
    }
  }
}
```

**本实验采用的对应关系：`{0: 1, 1: 2}`**（方法：`desk_rotated_tracked_centroids`）。

桌面对齐旋转（假设/近似，不得当作与官方预处理点云完全相同的 R）：

- computed=True，来源=tracked_points label 0, mocap frame 0, Mahalanobis inliers，inliers=1078/1084
- 说明：Official pcds2bboxs.py computes R from the *preprocessed* segmented point cloud of label 0, then applies cloud @ R.T and drops label 0. This R is an approximation from on-disk tracked_points, not claimed identical.

## 4. 几何与官方 BBox 约定

官方 `BoundingBox.corners()`：

```python
offs = [[sx,sy,sz] for sx in (-0.5,0.5) for sy in (-0.5,0.5) for sz in (-0.5,0.5)]
corners = center + (offs * extent) @ rotation.T
```

不能把任意两组角点的差直接当成坐标轴，必须按上述排列恢复。本阶段已按该约定提取 center / extent / rotation。

官方 `compute_bbox_sequence` 在参考帧做一次 PCA bbox，其后各帧只用跟踪点做 Kabsch/SVD 刚体变换去搬运这个参考框。因此：

- BBox 0 extent 是否在数值容差内恒定：True，max_abs_dev=[3.3306690738754696e-16, 1.3877787807814457e-16, 8.326672684688674e-17]，ref_extent=[0.31781735172014897, 0.16159886614397007, 0.09485144284519015]
- BBox 1 extent 是否在数值容差内恒定：True，max_abs_dev=[7.771561172376096e-16, 2.7755575615628914e-16, 1.249000902703301e-16]，ref_extent=[0.8059940388409758, 0.28277310523855764, 0.10318145362730467]

若 extent 恒定，这是流水线设计结果，不能解释为“物体真实尺寸从未变化的观测”。

有效帧统计：
- BBox 0: 186/186 帧有效（非全零且有限）。
- BBox 1: 186/186 帧有效（非全零且有限）。

## 5. 异常轨迹诊断（原始轨迹已保留，未平滑）

### BBox 0（映射 Label 1）

- 最大中心步长：0.022449（任务书预期值约 1.127 m 仅作对照，单位是否为米见第 7 节）
- 发生在 mocap 帧 173
- 平均/中位/P95 步长：0.002811 / 0.002068 / 0.007635

### BBox 1（映射 Label 2）

- 最大中心步长：1.126738（任务书预期值约 1.127 m 仅作对照，单位是否为米见第 7 节）
- 发生在 mocap 帧 147
- 平均/中位/P95 步长：0.090962 / 0.041995 / 0.324029

- BBox 0 (mapped label 1): max center step = 0.022449 data units at mocap frame 173 (processed frame 346, t=11.533333333 s).
  Isolated spike (distance if mid frame skipped)=0.021160127092251353: False
  Corresponding tracked-point centroid step (raw frame, not desk-rotated): 0.018838
  Visibility fraction prev/cur/next: 0.8941798941798942, 1.0, 1.0
  Finite tracked points prev/cur/next: 189, 189, 189

诊断分类（能确定的写事实，不能确定的标为假设）：
- 遮挡 / 可见性：当前可见性比例=1.0（事实，若可得）。若可见性并未同时崩溃，则不能把跳变单单归因于“全部点不可见”。官方脚本只在 *全部* 跟踪点不可见时把 bbox 写成全零。
- 跟踪点质心步长（0.0188）与 bbox 中心步长（0.0224）量级接近，点云本身也可能发生了大位移（需结合可视化）。
- 跳变后中心并未立刻回到原处，不能仅用“单帧毛刺”解释。
- 人手介入：segmentation / tracking 联络图显示操作者的手在抬臂过程中进入画面并接触左臂与躯干。这是已观察到的现象，可能造成掩膜泄漏或点云污染，但是否就是最大跳变的直接原因，需要对照跳变帧画面再判断，此处不把相关当作已证明因果。
- 部件索引切换：质心匹配在全序列上支持稳定的 bbox↔label 对应；最大跳变若只发生在运动臂而非两框互换，则不像整段索引对调。局部单帧对调会在 3D 预览中检查。
- **禁止**：不得在未保留上述原始轨迹与诊断的情况下，仅用平滑消除该跳变。

- BBox 1 (mapped label 2): max center step = 1.126738 data units at mocap frame 147 (processed frame 294, t=9.8 s).
  Isolated spike (distance if mid frame skipped)=1.1422754118475733: False
  Corresponding tracked-point centroid step (raw frame, not desk-rotated): 0.450509
  Visibility fraction prev/cur/next: 0.0684931506849315, 0.136986301369863, 0.2328767123287671
  Finite tracked points prev/cur/next: 73, 73, 73

诊断分类（能确定的写事实，不能确定的标为假设）：
- 遮挡 / 可见性：当前可见性比例=0.136986301369863（事实，若可得）。若可见性并未同时崩溃，则不能把跳变单单归因于“全部点不可见”。官方脚本只在 *全部* 跟踪点不可见时把 bbox 写成全零。
- 跟踪点质心步长（0.4505）与 bbox 中心步长（1.1267）量级接近，点云本身也可能发生了大位移（需结合可视化）。
- 跳变后中心并未立刻回到原处，不能仅用“单帧毛刺”解释。
- 人手介入：segmentation / tracking 联络图显示操作者的手在抬臂过程中进入画面并接触左臂与躯干。这是已观察到的现象，可能造成掩膜泄漏或点云污染，但是否就是最大跳变的直接原因，需要对照跳变帧画面再判断，此处不把相关当作已证明因果。
- 部件索引切换：质心匹配在全序列上支持稳定的 bbox↔label 对应；最大跳变若只发生在运动臂而非两框互换，则不像整段索引对调。局部单帧对调会在 3D 预览中检查。
- **禁止**：不得在未保留上述原始轨迹与诊断的情况下，仅用平滑消除该跳变。

## 6. 可视化产物

- 2D 原视频叠加 BBox 投影：`visualizations/bbox_overlay.mp4` — 成功
- Mask + Tracking 叠加（MoCap 帧）：`visualizations/mask_track_overlay.mp4` — 成功
- 三维 Point Cloud + BBox：`visualizations/bbox_3d_preview.mp4` — 成功
- 中心/尺寸/步长曲线：`visualizations/bbox_center_extent_steps.png`、`visualizations/bbox_center_trajectories.png`
- 跳变邻帧 3D 静帧：`visualizations/jump_bbox*_m*.png`

用于 2D 投影的针孔拟合（在磁盘 raw tracked_points 与 2D tracks 上，假设点在相机坐标系）：{'fx': 0.008637731741274362, 'fy': -0.0011390913811137502, 'cx': 312.8391760361409, 'cy': 370.1932694137636, 'n': 17498, 'reproj_median_px': 139.44273926567973, 'reproj_mean_px': 146.32647551832576, 'reproj_p95_px': 277.54589362598216}。这是估计的相机模型，**不是**完整标定，不得称为已完成公制相机标定。

## 7. 尺度与棋盘格

- 官方注释把 densify/voxel 参数写成 `[m]`，Pi3 点图也常被当作近似公制。这只是实现注释与惯例，本阶段**没有**独立的棋盘格方格尺寸或尺规测量来证实 1.0 数据单位 = 1.0 米。
- 因此任务书中“约 1.127 m 的中心跳变”若与实测最大步长接近，只能说“数值接近预期”，不能在本阶段把单位锁定为米。后续报告中将使用“数据单位（官方实现按米注释）”。
- 棋盘格：画面中确实存在，可作为地面/桌面平面的视觉参照；官方对齐用的是 label 0 桌面点云，不是棋盘格角点，也不是 ArUco。

## 8. 其他观测

- 既有 `diagnostics.json` 为上一次 MoCap 流水线写出的摘要，本报告不以它替代实测，只作对照：`center_step_max_per_part` 在该文件中为 {'0': 0.022448674934252424, '1': 1.1267384463640557}。
- `stage_timings.csv` 显示 Pi3 interval=1 返回码为 1（失败），interval=2 成功。本实验不重跑。
- `working_dir.tar.gz` 含 `point_maps/` 等；本阶段如需点图，只把选中成员解压到实验目录 `intermediate/m0/extracted_point_maps/`，不改原归档。
- 本实验唯一动作来源是 MoCap BBox 与跟踪数据，不使用 `motion/` 下 MoGen、`results.npy` 或 BVH。

## 9. 产物路径

- `reports/AUDIT_REPORT.md`（本文件）
- `reports/bbox_audit.csv`
- `reports/source_manifest.json`
- `intermediate/m0/bbox_geometry_raw.npz`
- `logs/m0_audit.log`
- `logs/m0_status.json`

## 10. 事实 / 假设 / 未测项

- **事实**：Label 语义、数组形状与统计、采样间隔、原始跳变数值、extent 是否恒定、原始文件未被修改。
- **假设/近似**：由 tracked_points 重建的桌面旋转 R 与官方预处理点云的 R 不完全相同；针孔相机模型；跳变原因的倾向性判断。
- **未测/本阶段不做**：重跑 Pi3/SAM2/CoTracker3；完整公制标定；平滑后的轨迹（有意保留到 M1，且 M1 必须同时保留 Raw 与 Clean）。

---

## 11. 可视化复核与 2D 坐标修正（北京时间 2026-12-04 22:08 CST）

第一版 `bbox_overlay.mp4` / `mask_track_overlay.mp4` 把 `pred_tracks` 直接画在 1080×1920 画面上。实测 `pred_tracks` 的坐标范围约为 0–505，与 `annotation_base.png` 的 504×504 一致；而 `annotation_base.png` 是 `first_frame.png`（1080×1920）非等比拉伸到正方形（MAE≈1.87）。因此第一版轨迹全部挤在画面左上角，**不能**作为 2D 叠加验收依据。

已用缩放 `u *= 1080/504`、`v *= 1920/504` 覆盖写出新的两个视频（`scripts/fix_m0_overlays.py`，runner 日志 `logs/m0_overlay_fix_runner.log`，`exit=0`）。3D 预览不依赖该坐标系，未重渲。

修正后的第 0 帧：橙色点落在躯干，绿色点落在人偶左臂，蓝色点落在桌面，与 Label 语义一致。

### 跳变帧画面（mocap 147 = processed 294 = t=9.8 s）

修正后的叠加显示：两只操作者的手进入画面，左手扶住躯干，右手握住人偶左臂；左臂大约抬到水平，前臂大部分被手遮挡。可见的绿色跟踪点很少，集中在上臂靠近肩部处。这与可见性比例 prev/cur/next = 0.068 / 0.137 / 0.233 一致。

3D 预览中，红色左臂 BBox 在 mocap 146 位于躯干一侧较远处，mocap 147 跳到躯干另一侧附近；绿色点在 147 帧仍有一部分留在原区域。结合「不是孤立尖峰」（跳过后中心没有回到原处）、跟踪点质心步长 0.45 小于 BBox 中心步长 1.127，**假设偏向**：低可见性 + 人手遮挡下，官方 Kabsch/SVD 仍使用全部有限 3D 跟踪点（73 个始终有限）搬运参考框，导致刚体解不稳定。这不是已证明的唯一因果，但原始轨迹、可见性和画面均已保留。

### 未能完成的 2D BBox 投影

在 504 空间缩放到视频像素后，用 Label 1+2（点数与 `tracked_points` 一致）拟合针孔模型，重投影中位误差仍约 159 px，未用于画 BBox 线框。说明磁盘上的 `tracked_points` 3D 坐标不是简单的未畸变相机坐标系，或轴约定与针孔模型不符。2D 叠加目前以跟踪点为准；BBox 的三维关系见 `bbox_3d_preview.mp4`。不得将失败的针孔拟合称为相机标定。

### 其他实测补充

- `tracks.npy` 的 `obj_id_nums` 为 `{0: 1091, 1: 189, 2: 73}`，合计 1353，与 pred 形状一致。
- `tracked_points.npy` Label 0 为 1084 点（不是 1091），Label 1/2 分别为 189 与 73。Label 0 差 7 个点，桌面的 2D–3D 点不能按索引一一对应。
- `video_segments.npy` 是以 mocap 帧号为键的 dict，每帧又是 dict，不是单一稠密数组。第一版脚本因此没有画出分割掩膜；分割语义已由官方 `annotation_mask_*.png` 与 `segmentation_contact.jpg` 确认。掩膜逐帧叠加可在后续补做，不阻塞 M0 语义审查。

第一版错误叠加视频已被覆盖；本修正写入报告，不把“视频文件存在”等同于第一版叠加正确。

