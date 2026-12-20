# 复现命令清单（COMMANDS.md）

实验编号：`20261220-simple-motion-comparison-r01`
工作区：`D:\Projects\SSH\ican`（WSL2 路径：`/mnt/d/Projects/SSH/ican`）
硬件环境：NVIDIA GeForce RTX 5060 Laptop GPU（8151 MiB，WSL2 Ubuntu 22.04）
实验根目录：`experiments/mogen_comparison/20261220-simple-motion-comparison-r01`

## 0. 输入校验与关键帧抽样

```powershell
# 查看 6 段原视频元数据
Get-ChildItem "D:\Projects\SSH\ican\Input_Videos\Simple_Test\*.mp4" | ForEach-Object {
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,codec_name -of default=noprint_wrappers=1 $_.FullName
}
```

## 1. DancingBox 分段 MoCap（Pi3 + SAM2.1 + CoTracker3 + 3D PCA OBB）

> 注：官方 `Pi3/testPi3.py` 会把 1920×1080 强行压扁成 504×504；本轮修复为等比例缩放 **672×378**（像素总数 254,016 ≈ 504×504，显存与耗时相同，但消除 1.78× 横向畸变）。

```bash
# 1.1 串行运行 6 段视频 Pi3（加载本地 model.safetensors，每段 26–30 帧以适配 6 GB 可用显存）
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_pi3_all.sh

# 1.2 生成首帧坐标网格并写入像素级点击提示（clicks.json）
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/plot_click_grids.py
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/write_clicks.py

# 1.3 运行 SAM2.1 多对象分段（首次全跑）
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_sam2_all.sh

# 1.4 视觉复核后对 tpose-arms (v2) 与 standing-leg-knee (v3/v4: --fresh_state --non_overlap) 重跑修正
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_sam2_fix2.sh
# standing-leg-knee v4（增加 M00/M01 加密锚点，--fresh_state --non_overlap）
wsl -d Ubuntu-22.04 -- bash -lc "source /home/felix/miniconda3/etc/profile.d/conda.sh && conda activate s1bbox && python /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_sam2.py --images_dir /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/mocap/standing-leg-knee/pi3_work/images_processed --clicks_json /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/mocap/standing-leg-knee/clicks.json --out_npz /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/mocap/standing-leg-knee/masks/raw_masks.npz --overlay_dir /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/mocap/standing-leg-knee/overlays --meta_out /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/logs/mocap/standing-leg-knee_sam2_v4.json --fresh_state --non_overlap"

# 1.5 CoTracker3 Offline 点追踪 + 3D PCA 包围盒与肢体轴向量拟合（对齐 X-Bot Y-up）
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_cotracker_and_bbox_all.sh
```

## 2. 构建 M5（Direct IK）、M6（Linear SLERP）、M7（Smooth PCHIP）与 UniMate 52 关节输入

```bash
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/build_ik_all.sh
```

## 3. 运行 M1（DancingBox 原生 MoGen，seed 42 / 43）

```bash
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_m1_all.sh
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/convert_m1_to_xbot.py
```

## 4. 运行 M2 / M3（Box2UniMate_A Dense & Sparse，win60 + full，seed 42 / 43）

> 注：必须指定 `HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1` 以使用本地缓存的 `google/flan-t5-base`，避免在线连接超时挂起。

```bash
wsl -d Ubuntu-22.04 -- bash -lc "source /home/felix/miniconda3/etc/profile.d/conda.sh && conda activate unimate && export HF_HOME=/home/felix/hf-cache && export HF_HUB_OFFLINE=1 && python /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_unimate_batch.py --exp_dir /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01 2>&1 | tee /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/logs/unimate/batch_all.log"
```

## 5. 运行 M4（MoCapAnything V2，复用 X-Bot 52 关节 zoo 资产）

```powershell
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/generate_mav2_configs.py
```
```bash
wsl -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/run_mav2_all.sh
```
```powershell
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/convert_mav2_to_xbot.py
```

## 6. 指标计算、曲线绘图、人工标注关键帧、Blender 导出与对比视频

```powershell
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/evaluate_and_plot.py
python experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/print_summary.py
```
```bash
# 提取供人工标注的原视频关键帧（88 张 JPG + CSV 模板）
wsl -d Ubuntu-22.04 -- bash -lc "source /home/felix/miniconda3/etc/profile.d/conda.sh && conda activate s1bbox && python /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/extract_annotation_keyframes.py"

# Blender 导出 .blend / .glb / .fbx 及 GLB 回读校验 + LBS 网格缓存
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/blender-4.0.2-linux-x64/blender --background --python /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/export_xbot_blender.py -- /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01 all 2>&1 | tee /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/logs/blender_export.log"

# 渲染 6 段同步对比视频、汇总预览 summary_overview.mp4 和静态关键帧拼图
wsl -d Ubuntu-22.04 -- bash -lc "source /home/felix/miniconda3/etc/profile.d/conda.sh && conda activate s1bbox && python /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/scripts/render_comparisons.py 2>&1 | tee /mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/logs/render_comparisons.log"
```
