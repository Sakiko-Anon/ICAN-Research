# DancingBox 测试报告（TEST_REPORT）

日期：2026-11-22 ｜ GPU：RTX 5060 Laptop（sm_120, 8GB）｜ PyTorch 2.14.1+cu130 ｜ WSL2 Ubuntu 22.04

> 说明：本机显存 8 GB、WSL 内存仅 7 GB，因此对官方默认参数做了降载调整（均有记录），全部结果均为真实模型推理输出，未跳过任何推理步骤。

## 1. MoGen 单独测试（官方示例 bboxs.npy → 3D 骨骼动画）✅

命令（工作目录 `DancingBox/step2_motion`，conda 环境 `s2motion`，脚本 `run_mogen_test.sh`）：

```bash
python -m sample.custom_generate_sequence \
  --model_path ./ckpt/model.pt --num_repetitions 1 \
  --output_dir ../../results/ \
  --hint_path ../examples/ASingleBoxJumpping/bboxs.npy \
  --torso_idx 0 --target_height 1.3 --y_offset 0.2 \
  --no_vis_bbox --no_dataset --text_prompt 'jump'
```

| 项目 | 结果 |
|---|---|
| 状态 | ✅ 成功（exit 0） |
| 耗时 | 72 s（含模型/CLIP 加载、10 个旋转视角采样、10 段 mp4 渲染） |
| 显存 | 峰值约 3.2 GB（含系统常驻约 3.1 GB，模型推理本身 <1 GB） |
| 输出 `results/results.npy` | motion `(10, 22, 3, 58)`，22 关节 XYZ；min -1.19 / max 2.30 / std 0.64（非退化真实运动） |
| 预览 mp4 | `sample00…09_rep00.mp4`（h264, 300×300, 58 帧, 20 fps），目检为地面上的跳跃人形 |

修复过程（均为真实错误—修复—复测循环）：
1. `chumpy` 与 NumPy ≥1.24 不兼容 → 环境级 `sitecustomize.py` 别名垫片（未改仓库代码）。
2. matplotlib ≥3.7 下 `ax.lines=[]` 只读 → 改为 `remove()` 循环（曾因此得到 3 KB 空白 mp4，修复后复测确认有人形）。
3. matplotlib ≥3.4 下 `p3.Axes3D(fig)` 不自动注册 → 改为 `fig.add_subplot(111, projection='3d')`。

## 2. BVH 导出与 Blender 验证（MoGen 输出）✅

```bash
cd DancingBox/tools
python get_bvh.py <workspace>/results/results.npy -o <workspace>/results/bvh
```

| 项目 | 结果 |
|---|---|
| 状态 | ✅ 成功，10 个 BVH（`000.bvh…009.bvh`，各约 42 KB），14 s |
| Blender 验证 | Blender 4.0.2 无头模式导入成功：1 骨架 / 22 骨骼 / 帧 1–58 / 69 fcurves |

## 3. MoCap 单独测试（RGB 视频 → 3D Bounding Box）✅

输入：官方示例视频 `step1_bbox/myvideos/008593amraiseArm.mp4`（1920×1080, 60 fps, 123 帧, 3.96 s，内容：手持木质人偶举臂）。

逐阶段结果（脚本 `run_mocap_*.sh`，conda 环境 `s1bbox`）：

| 阶段 | 状态 | 耗时 | 输出 |
|---|---|---|---|
| Pi3 单目 3D 重建 | ✅（降载 interval=4） | 95 s | 30 帧点图 `point_maps/*.npy|ply` + 预处理帧 `images_processed/`（504×504） |
| SAM2 交互标注 | ✅（以脚本生成 clicks.json 替代 Gradio 人工点击） | — | `clicks.json`：obj0=桌面（地面）、obj1=人偶躯干、obj2=人偶右臂（含跨部件负样本点，符合 README Note2 逻辑） |
| SAM2 视频分割 | ✅ | 40 s | 90 个分割点图 + `video_segments.npy`；目检 overlay：桌面/躯干/右臂三色分割准确 |
| CoTracker3 点跟踪 | ✅ | 21 s | `tracked_points.npy`、`tracks.npy`、`vis_tracks*/video.mp4` |
| pcds2bboxs 包围盒 | ✅ | 9 s | **`bboxs/bboxs.npy`（30, 2, 8, 3）**，无全零帧，场景尺度合理（躯干盒对角约 0.59 m） |

遇到的坑与修复：
1. **Pi3 全帧（interval=1, 123 帧）与 interval=2（62 帧）在本机不可行**：36 层解码器的全局注意力 token 数随帧数二次增长，且本机无 CUDA RoPE2D 扩展（日志：`cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead`）。62 帧跑 45 min 未完成；123 帧首次尝试时叠加多路后台下载，耗尽 7 GB WSL 内存导致系统卡死重启。改为 interval=4（30 帧）后 95 s 完成。RTX 4090（24 GB + 更快注意力）上官方 interval=1 应可运行。
2. `pcds2bboxs.py --save_vis False` 因 `type=bool` 解析为 `True` → 触发 Open3D OffscreenRenderer，WSL 无 EGL 时 `eglInitialize failed` 段错误。已修补为 str2bool（`compat fix` 标注），关闭渲染后 9 s 完成。

## 4. 端到端流程（视频 → bbox → 动作 → BVH）✅

```bash
python -m sample.custom_generate_sequence \
  --model_path ./ckpt/model.pt --num_repetitions 1 \
  --output_dir <workspace>/results_e2e/ \
  --hint_path ../results/working_dir_008593amraiseArm/bboxs/bboxs.npy \
  --torso_idx 0 --target_height 1.3 --y_offset 0.2 \
  --no_vis_bbox --no_dataset --text_prompt 'raise one arm'
python tools/get_bvh.py <workspace>/results_e2e/results.npy -o <workspace>/results_e2e/bvh
```

| 项目 | 结果 |
|---|---|
| MoGen（真实 MoCap hint） | ✅ 66 s，10 视角采样；`results_e2e/results.npy` motion `(10, 22, 3, 30)`，std 0.51 |
| 预览 mp4 | `results_e2e/sample00…09_rep00.mp4`（30 帧），目检为举臂人形动画，与输入动作语义一致 |
| BVH | ✅ 10 个 BVH；Blender 4.0.2 导入验证通过（22 骨骼，帧 1–30，69 fcurves） |

## 5. 复现命令速查

```bash
# MoGen 官方示例（最低目标）
bash run_mogen_test.sh
# MoCap 分段（需先按 clicks.json 标注；交互方式见 SETUP_REPORT 第 6 节）
bash run_mocap_pi3.sh && bash run_mocap_sam2.sh && bash run_mocap_cotracker.sh && bash run_mocap_bbox.sh
# 端到端 + BVH
bash run_e2e_mogen.sh && bash run_e2e_bvh.sh
```

## 6. 输出文件位置

| 内容 | 路径 |
|---|---|
| MoGen 官方示例结果 | `results/`（results.npy、10×mp4、motion_data_*.pkl、`bvh/`） |
| MoCap 中间产物与 bbox | `DancingBox/results/working_dir_008593amraiseArm/`（point_maps、images_processed、video_segments.npy、tracked_points.npy、tracks.npy、`bboxs/bboxs.npy`） |
| 端到端结果 | `results_e2e/`（results.npy、10×mp4、`bvh/`） |

## 7. 性能与瓶颈记录

| 项目 | 数据 |
|---|---|
| MoGen 采样 | ~20–40 s / 10 样本（1000 步 DDPM），显存 <1 GB |
| Pi3（30 帧） | 95 s；瓶颈为无 CUDA RoPE2D 扩展 + 笔记本 GPU |
| Pi3（62 帧） | >45 min 未完成（全局注意力二次增长），不推荐在本机尝试 |
| SAM2 分割 | 40 s / 30 帧（large 模型） |
| CoTracker3 | 21 s / 30 帧 |
| pcds2bboxs | 9 s |
| Blender BVH 导入 | <1 s |
