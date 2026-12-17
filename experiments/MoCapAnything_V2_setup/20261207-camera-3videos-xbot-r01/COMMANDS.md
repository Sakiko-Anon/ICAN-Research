# COMMANDS — 20261207-camera-3videos-xbot-r01

时间 Asia/Shanghai（UTC+8）。以下为本轮 X-Bot 复测的可复现命令与脚本入口。

## 环境

```bash
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
export PYTHONPATH=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
export MOCAP_SKIP_CLEAN=1
```

## 1. Custom Rig 预处理（X-Bot，显式 +Z 朝向）

```bash
bash scripts/preprocess_all.sh
# 包含 move_fbx, fix_fbx (65 -> 52 骨), extract_char, align_faces (front=[0,0,1]),
# rotate_bvh, extract_pose, species_info, scale_cache
```

## 2. 1 帧参考特征（Windows Blender + DINOv2）

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -noaudio --python scripts\render_one_ref_frame_win.py -- "rig\original\X Bot.fbx" "preprocessing\work\zoo\image\XBot#XBot-Motion\y0\000000.png"
```

```bash
bash scripts/encode_ref.sh
```

## 3. 修复 static_rot_joints 并运行 32 帧冒烟

```bash
python scripts/fix_xbot_static_joints.py
bash scripts/run_smoke.sh
python scripts/verify_full_video.py smoke 32
bash scripts/blender/run_bvh_to_character.sh smoke
```

## 4. 三视频串行完整推理（371 / 411 / 362 帧）

```bash
bash scripts/rerun_all_3videos.sh
# 内部串行执行：
#   bash scripts/run_video.sh video01 && python scripts/verify_full_video.py video01 371
#   bash scripts/run_video.sh video02 && python scripts/verify_full_video.py video02 411
#   bash scripts/run_video.sh video03 && python scripts/verify_full_video.py video03 362
```

## 5. Blender X-Bot 角色烘焙与 Cycles 渲染

```bash
bash scripts/blender/run_all_blender.sh
```

## 6. 指标统计与预览图生成

```bash
python scripts/analyze_metrics.py
python scripts/build_manifest.py
```
