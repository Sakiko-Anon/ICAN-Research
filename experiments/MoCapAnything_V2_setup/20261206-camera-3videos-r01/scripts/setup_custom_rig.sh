#!/usr/bin/env bash
set -eo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
WORK=$EXP/preprocessing/work
mkdir -p "$WORK/Truebone_Z-OO/Mannequin22" "$WORK/videos" "$WORK/zoo" "$EXP/logs/preprocessing"
# copy FBXs (shortest name = base)
cp -f "$EXP/rig/processed/Mannequin22/Mannequin22.fbx" "$WORK/Truebone_Z-OO/Mannequin22/"
cp -f "$EXP/rig/processed/Mannequin22/Mannequin22-Motion.fbx" "$WORK/Truebone_Z-OO/Mannequin22/"
# videos with required prefix
cp -f "$EXP/inputs/normalized/01_VID_20261203_183137.mp4" "$WORK/videos/Mannequin22#video01.mp4"
cp -f "$EXP/inputs/normalized/02_VID_20261203_183244.mp4" "$WORK/videos/Mannequin22#video02.mp4"
cp -f "$EXP/inputs/normalized/03_VID_20261203_183359.mp4" "$WORK/videos/Mannequin22#video03.mp4"
# short smoke clip ~32 frames from video01
FF=$("$REPO/../" 2>/dev/null || true)
FFMPEG=$(python3 - <<'PY'
import imageio_ffmpeg
print(imageio_ffmpeg.get_ffmpeg_exe())
PY
)
"$FFMPEG" -y -i "$WORK/videos/Mannequin22#video01.mp4" -vf "select=lt(n\,32)" -vsync 0 -c:v libx264 -crf 18 -an "$WORK/videos/Mannequin22#smoke32.mp4" || \
"$FFMPEG" -y -i "$WORK/videos/Mannequin22#video01.mp4" -frames:v 32 -c:v libx264 -crf 18 -an "$WORK/videos/Mannequin22#smoke32.mp4"
ls -la "$WORK/Truebone_Z-OO/Mannequin22" "$WORK/videos"
echo SETUP_CUSTOM_RIG_DONE
