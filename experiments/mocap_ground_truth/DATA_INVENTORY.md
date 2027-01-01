# 数据资产清单与核对记录

2026-12-18 只读检查。相对路径从 ICAN 根目录起算。Git HEAD `fa6521dc85a41d34a6434596f44e170e37943826`。原工作树有未跟踪的 dancingbox 脚本、分臂 r01 中间件和 unimate 文件，另有忽略的大文件。下文是本机实存情况，单独检出该提交无法保证得到这些文件。未检查远端云盘副本，未跑推理或人工测点。

## 原片与主键

目录 [dancingbox/Assets/Camera](../../dancingbox/Assets/Camera/)。对每个 mp4 计算 SHA256，与下述 DB 的 `input/metadata.json` 和 M22 的 `inputs/input_manifest.csv` 原片字段一致。逐帧读 PTS，全部 HEVC，存储宽高 1920×1080，显示矩阵 -90°，FFmpeg 默认显示正立 1080×1920。时间基 1/90000，首 PTS 0，相邻差全部 3000，故源帧 **S 从 0 开始，t=S/30 秒**。时长含末帧展示时间。

|ID / 文件|字节|帧数 / 时长 s|末 PTS|原片 SHA256|
|---|---:|---:|---:|---|
|01 VID_20261203_183137.mp4|25800976|371 / 12.366667|1110000|`e7b65892530d6c2871764dd9009730e1f3e0d09036c6b575bfcd30bac234f422`|
|02 VID_20261203_183244.mp4|27691633|411 / 13.700000|1230000|`cfd8717164a38f056d7bb191ac0def7ad93a805e1227873353ca3d5dbe4e6de7`|
|03 VID_20261203_183359.mp4|25831741|362 / 12.066667|1083000|`2e4dd60570c24f985f429397b9451ea89564da4910238985dccbd40e1ed80f60`|

核查方法用 `ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,avg_frame_rate,time_base,duration,nb_frames:stream_tags=creation_time:stream_side_data=rotation:frame=pts -of json <原片>` 和 SHA256。另用 FFmpeg 在内存中查看每段 12 张等间距缩略图（步长依次为 32、36、32）及以下局部样本。以下描述仅限目检，不是逐关节可见性裁决。

|片段|代表性源帧及画面|用途与局限|
|---|---|---|
|01|S0 正面下垂，42、64 手握左前臂，80 附近展开，92、128 抬高，224 屈臂，294 手挡臂，334 回落，360 放开|左肩肘腕及遮挡恢复。手和木掌交界难判，前臂可见不保证腕可见|
|02|S0 手已入画，72 握腿，108–180 屈膝，252 外展，306、314 前景手遮腿，396 放开|髋膝踝。向镜头运动伴随投影缩短，支杆与腿重叠|
|03|S32 双手握臂，64–92 双臂展开抬高，128 后手移到下肢，192、240、288、352 可见不同腿姿和上端截断风险|双侧身份、遮挡与失效。逐点区分手尖和腕是否出画|

容器创建时间 UTC 10:31:50、10:32:59、10:34:11，动作也不同。三次拍摄无同一动作同步证据，所查目录未找到对应多机内外参、同步测量或独立铰链坐标。桌面图案不提供这些信息。三段共 1144 帧，仅作为三个单目 trial。

## DancingBox 旧捕捉

DB = [dancingbox/results_5090/camera_tests](../../dancingbox/results_5090/camera_tests/)，历史 ID `20261203-dancingbox-camera3-5090`。下列相对路径位于各 `video_0N/`。逐行核对 `input/frame_mapping.csv`、`mocap/mocap_frame_mapping.csv` 中 processed、original 与时间。前者恒等，后者按行号 M 得下表。`input/processed_h264.mp4` 为转码件。`input/clicks.json`、`annotation_base.png`、`annotation_points.png` 属于 504 方图上的分割提示。

|片段|M→S / Hz|`mocap/bboxs.npy` float64 [时间,部件,角,xyz]|逐部件全零帧数|复算相邻中心步长|
|---|---|---|---|---|
|01|0…185 → 2M / 15|186×2×8×3|0, 0|左臂 M147/S294 为 1.126738，M167/S334 为 0.475255|
|02|0…205 → 2M / 15|206×2×8×3|0, 2|左腿 M153/S306 和 M157/S314 全零，最大步长 0.278277 在进入首个零框时|
|03|0…361 → M / 30|362×5×8×3|0, 271, 281, 0, 0|两臂非零仅 91、81 帧，不能用全身非全零代替分部件覆盖|

复算逐框 `all(B==0, axis=(2,3))`、有限性和 `norm(diff(mean(B,axis=2),axis=0),axis=-1)`，步长归到后一帧，含零值，仅供回查 `mocap/diagnostics.json`。三数组全有限，数值采用原生单位，无独立米制校验。部件首列躯干，其后 01 左臂、02 左腿、03 双臂再双腿。03 按首帧点击从屏幕左至右推定木偶右、左，正式适配须以首帧重叠图确认。

实读以下三个 object NPY（只对来源核验的本地文件读取，勿反序列化外来 pickle）。`video_segments.npy` 按 M→对象 ID 存放，首帧 mask 为 [1,504,504]。`tracks.npy` 内 `queries[1,Q,3]`、`pred_tracks[1,T,Q,2]`、布尔 `pred_visibility[1,T,Q]`、`obj_id_nums`。`tracked_points.npy` 按 ID 存 [T,N,3]。

|ID|T / Q|obj_id_nums 从 0 开始|tracked_points 各 N|
|---|---|---|---|
|01|186 / 1353|1091,189,73|1084,189,73|
|02|206 / 1440|1170,187,83|1162,187,83|
|03|362 / 400|279,46,17,17,20,21|277,46,17,17,20,21|

ID 0 桌面点数在两文件间不同。按 `dancingbox/DancingBox/step1_bbox/pcds2bboxs.py` 的 `obj_id_nums` 切分 2D 可见性，再核各 ID 与点序，不用 3D 数量作偏移。该代码移除桌面并由跟踪点估计变换。`Pi3/pi3/utils/basic.py` 对输入直接 resize。回映前实测有无额外裁剪。`mocap/{tracking,segmentation}.mp4` 用于诊断。每段还有 `motion/bvh/000…009.bvh`、`motion/generated.bvh`、`retarget/` 及根级 `validation.json`。候选、角色回读、对比视频通过与否都不能证明捕捉精度。[旧报告](../../dancingbox/results_5090/camera_tests/CAMERA_TEST_REPORT.md) 还记录 01/02 全采样和 03 较高查询率显存失败。

## 01 的后续实验

均在 [experiments/dancingbox](../dancingbox/)，M 对应 2M 源帧。历史版本单列，严禁覆盖或把人工提示帧当盲测。

|实验 ID|实查证据与解释|
|---|---|
|20261209-video01-arm-split-5090-r01|`archive/B_v01/logs/manual_crosscheck.json` 有 68 帧小样记录。下轮 `audit/failure_intervals.csv` 的 B_v01 threshold 显示 M20 单帧不确定空段、21–35 遮挡空段、36–67 主要重合。目录设备名不能代替实际日志|
|20261209-video01-arm-split-5060-r02|`audit/visibility_annotations.csv` 68 行前臂依次 VISIBLE 16、PARTIAL 4、UNCERTAIN 1、OCCLUDED 17（M21–37）、UNCERTAIN 1、PARTIAL 29。`outputs/B_v03b/full/threshold_masks.npz` 有 mocap、ids、masks。部件审查仅供设计分层|
|20261209-video01-arm-split-5060-r03|`audit/seam_short.csv` M39 的 B_v03b 与 C1 交集分别 1315、0 px。`audit/frame_metrics.csv` 中 B1 前臂 M46→47 阈值面积 696→634，M47 仍 major_overlap。可见性表明确复用 r02，不能算第二标注者|
|20261210-video01-arm-split-full-5060-r01|`scripts/geometry_split.py` 给顺序。`audit/frame_metrics.csv` 558 行。`bbox/bboxs_observation_supported.npy` [186,3,8,3] 有限躯干/上臂/前臂 186/100/73，交集 61。`bboxs_candidate.npy` 三列同时有限 126。M116 起前臂无支持，M147、167 双段 UNCERTAIN。报告记录 M40 重建、M46 校正与借用躯干，须披露人工条件|
|20261210-video01-mocap-full-r01|`bbox/bbox_validity.csv` 372 行，`bbox/bboxs_raw.npy` [186,2,8,3] 有限躯干 184、左臂 134。`bboxs_clean.npy` 双列 186，分别 2、52 帧 INTERPOLATED。M147、167 双列 UNCERTAIN。保留 `source_left_M/source_right_M`，勿将修补当恢复|

## MoCapAnything V2

[MAV2 档案](../MoCapAnything_V2_setup/) 中选 `20261206-camera-3videos-r01`（M22，Mannequin22）与 `20261207-camera-3videos-xbot-r01`（XBot）。12 月 5 日的 smoke、demo、setup、delivery、dance 和 M22 的 `archive/attemptA_inverted_input_20261207` 不进主评。

**输入溯源冲突。** M22 `inputs/frame_mapping/0N_mapping.json` 写 transpose=2，norm_sha256 前缀依次为 d2477fe7c1、b873d96767、e42e1eda37，和当前文件全部不符。`scripts/normalize_inputs.py` 亦保留旧指令。现 `inputs/normalized/` 的完整 SHA256 与 `inputs/input_manifest.csv` 及两轮 `preprocessing/work/videos_video0N/*.mp4` 逐片相等，前缀为 00ba6be299、adf57a594f、629c6d37b8。XBot 的 `inputs/` 本机为空。FFmpeg 默认显示的原片首帧与正立副本、DB 转码首帧缩至 108×192 灰度后平均绝对差均小于 0.33/255。应以实际字节及当前 CSV 为准，保留冲突记录。进入评估前仍须核查全时间轴和中末帧。参见 `metrics/attemptA_vs_upright.md`。

在每轮 `outputs/mav2_raw_video0N/videos_video0N/<rig>#video0N/` 下实读六套文件，T 按 01/02/03 为 371/411/362。

- `<rig>_<rig>_pose_pred.npy` 为 float32 [T,150,3]，`*_rot6d_pred.npy` 为 float32 [T,150,6]，均有限。01 的 pose 沿时间变化的槽分别为 1…21、1…51。150 是存储宽度，按 rig 元数据核序，不能统计为 150 个有效关节。
- `*_rot6d_pred.bvh` 六份 MOTION 数据行数均等于 T，Frame Time 0.033333。01 层级数分别 22 和 52（不计 End Site），关节名见[评估协议](EVALUATION_PROTOCOL.md)。`camera/camera_trajectory.npy` 是有限 float64 [T,3]，不能替代实拍标定。
- 两轮各查 `logs/video01/verification.json`、`outputs/blender/video01/video01_character.{blend,fbx,mp4}` 文件及 `metrics/metrics.csv`（M22）或 `metrics/summary.json`（XBot）。未启动 Blender 重验。两份 `patches/inference/video2pose2rot.py` 均有 wild 分支 `gt_pos = pred_pos` 和 `gt_rot = pred_rot`。记录的 MPJPE 零值是自比较，骨长方差和速度分位数也没有外部真值。

**缺口。** 本次未找到覆盖三片、可追到两人原始判断及裁决的 12 关节二维集，也未找到同一时刻多机独立三维参考。本目录的候选表是计划。帧包、双人标注、相机参数、三角点、适配器和评分表均待生成。
