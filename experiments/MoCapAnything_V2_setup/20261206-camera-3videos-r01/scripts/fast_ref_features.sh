#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
WORK=$EXP/preprocessing/work
ZOO=$WORK/zoo
LOG=$EXP/logs/preprocessing/fast_ref_features.log
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export PYTHONPATH=$REPO
export TRANSFORMERS_CACHE=$HF_HOME
BLENDER=/home/felix/blender-4.0.2-linux-x64/blender
mkdir -p "$ZOO/image/Mannequin22#Mannequin22-Walk/y0" "$ZOO/npz_train_image_only" "$EXP/logs/preprocessing"
ln -sfn "$ZOO" "$REPO/zoo"
ln -sfn "$WORK/videos" "$REPO/videos"
cat > "$EXP/scripts/render_one_ref_frame.py" <<'PY'
import bpy, sys
from pathlib import Path
argv = sys.argv[sys.argv.index("--")+1:]
fbx, out_png = argv[:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
# simple camera looking at origin
bpy.ops.object.camera_add(location=(2.2, -2.2, 1.6))
cam = bpy.context.object
cam.rotation_euler = (1.1, 0.0, 0.8)
bpy.context.scene.camera = cam
# light
bpy.ops.object.light_add(type='SUN', location=(3, -2, 5))
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.display.shading.light = 'STUDIO'
scene.display.shading.color_type = 'MATERIAL'
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.filepath = out_png
scene.frame_set(1)
bpy.ops.render.render(write_still=True)
print("WROTE", out_png)
PY
{
  echo "FAST_REF_START $(date)"
  FBX="$ZOO/fixed_fbx/Mannequin22/Mannequin22.fbx"
  OUTPNG="$ZOO/image/Mannequin22#Mannequin22-Walk/y0/000000.png"
  "$BLENDER" -b -P "$EXP/scripts/render_one_ref_frame.py" -- "$FBX" "$OUTPNG"
  ls -la "$OUTPNG"
  cd "$REPO"
  python preprocess/preprocess_image_only.py --dataset_root "$ZOO"
  echo "FAST_REF_END $(date)"
  find "$ZOO/npz_train_image_only" -type f -ls
  python - <<'PY'
import numpy as np
from pathlib import Path
p=Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/preprocessing/work/zoo/npz_train_image_only")
files=list(p.rglob("*.npz"))
print("npz count", len(files))
for f in files:
    z=np.load(f)
    print(f, {k:z[k].shape for k in z.files})
PY
} 2>&1 | tee "$LOG"
