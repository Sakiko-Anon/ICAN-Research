# DancingBox 自录视频实验交付索引

本目录包含三段自录视频的 MoCap、每段 10 个 MoGen 候选、六组角色动画、同步对比视频和实验报告。动作语义质量以 `CAMERA_TEST_REPORT.md` 为准：video_02 为较好的部分匹配，video_01 为有限部分匹配，video_03 为较差部分匹配；均不应理解为对源动作的完美复现。

## 直接验收

| 视频 | 原始输入 | 四画面对比 | 主候选 |
|---|---|---|---|
| video_01 左臂 | `video_01/input/VID_20261203_183137.mp4` | `video_01/comparison/comparison_video_01.mp4` | `video_01/motion/bvh/004.bvh` |
| video_02 左腿 | `video_02/input/VID_20261203_183244.mp4` | `video_02/comparison/comparison_video_02.mp4` | `video_02/motion/bvh/005.bvh` |
| video_03 双臂＋双腿 | `video_03/input/VID_20261203_183359.mp4` | `video_03/comparison/comparison_video_03.mp4` | `video_03/motion/bvh/000.bvh` |

三组总览：`overview/all_videos_comparison.mp4`。

四画面布局：左上原视频，右上 DancingBox Skeleton，左下 CesiumMan，右下 UBC Superhero。单视频为 1280×720、30 FPS、H.264/yuv420p；总览为 1920×1080。生成动作原生 20 FPS，按 MoCap interval 和源帧时间戳重定时到 30 FPS。

## 六组角色动画

每个角色目录均包含：

- `retargeted.blend`：Blender 动画工程。
- `retargeted.glb`：带动画和蒙皮的 glTF 二进制文件。
- `preview.mp4`：逐帧角色预览。
- `check.json`：骨骼映射、缩放、校准帧及 GLB 重导入/蒙皮检查。

路径统一为：

```text
video_01/retarget/CesiumMan/
video_01/retarget/UBC_Superhero/
video_02/retarget/CesiumMan/
video_02/retarget/UBC_Superhero/
video_03/retarget/CesiumMan/
video_03/retarget/UBC_Superhero/
```

## 每段实验文件

- `input/metadata.json`：原始参数、SHA256、处理副本信息。
- `input/frame_mapping.csv`：原视频与全帧 H.264 副本的逐帧映射。
- `input/contact_sheet.jpg`：输入关键帧联系表。
- `input/clicks.json`、`input/annotation_points.png`：SAM2 标注与目检图。
- `mocap/diagnostics.json`：包围盒形状、NaN/Inf、零帧、跳变和跟踪点检查。
- `mocap/diagnostics/`：Pi3、SAM2、CoTracker、BBox 的日志、耗时和显存采样。
- `mocap/mocap_frame_mapping.csv`：MoCap 采样帧到原始帧/时间戳的映射。
- `mocap/segmentation.mp4`、`mocap/tracking.mp4`：分割与跟踪可视化。
- `mocap/working_dir.tar.gz`：逐帧点云和其他完整工作目录归档；`.sha256`、`.contents.txt` 用于校验。
- `motion/results.npy`：10 个候选动作。
- `motion/bvh/000.bvh` 至 `009.bvh`：全部候选 BVH。
- `motion/candidate_contact_sheet.jpg`、`motion/candidate_metrics.json`：候选目检与数值比较。
- `motion/selection.json`：主候选及选择理由、已知限制。
- `motion/generated.bvh`、`motion/preview.mp4`：用于角色绑定的主结果。

## 目标模型

- `../../provided_models/CesiumMan/CesiumMan.glb`
- `../../provided_models/Universal Base Characters[Standard]/Base Characters/Godot - UE/Superhero_Male_FullBody.gltf`

MoGen 使用官方 `DancingBox/step2_motion/ckpt/model.pt`；权重 SHA256 和各段 Prompt 见 `motion/generation_config.json`。

## 验证与日志

- `validation.json`：本地对六组 GLB、预览帧差异、四画面编码及时间轴的最终验证。
- `archive_validation.json`：三份完整 MoCap 归档的 SHA256 和 tar 成员数验证。
- `CAMERA_TEST_REPORT.md`：完整输入、MoCap、MoGen、绑定、性能、失败重试和技术缺口分析。
- `overview/camera_job_logs.tar.gz`：全部后台任务日志和返回码。
- `overview/experiment_scripts.tar.gz`：实际执行脚本、官方采样脚本备份及兼容补丁。
- `../scripts/camera_local_validate.py`：本地验收脚本；在项目根目录执行：

```bash
python results_5090/scripts/camera_local_validate.py
```
