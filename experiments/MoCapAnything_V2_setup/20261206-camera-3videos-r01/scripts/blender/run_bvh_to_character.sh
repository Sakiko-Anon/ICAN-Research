#!/usr/bin/env bash
set -euo pipefail
exp="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
vid="${1:?usage: run_bvh_to_character.sh smoke or video01/video02/video03}"
case "$vid" in
  smoke)
    subject=smoke32
    out="$exp/outputs/blender_smoke_test"
    render=()
    ;;
  video01|video02|video03)
    subject="$vid"
    out="$exp/outputs/blender/$vid"
    render=(--render_mp4 "$out/${vid}_character.mp4" --res 540x960 --engine CYCLES --samples 4)
    ;;
  *) echo "Unknown video: $vid" >&2; exit 2 ;;
esac
mkdir -p "$out" "$exp/logs/blender"
exec 9>"$exp/logs/blender/.blender.lock"
flock 9
export TMPDIR="$exp/logs/blender"
export XDG_CACHE_HOME="$exp/logs/blender/cache"
export PYTHONDONTWRITEBYTECODE=1
blender=/home/felix/blender-4.0.2-linux-x64/blender
"$blender" -b -t "${BLENDER_THREADS:-8}" --python-exit-code 1 \
  --python "$exp/scripts/blender/bvh_to_character.py" -- \
  --bvh "$exp/outputs/mav2_raw_$vid/videos_$vid/Mannequin22#$subject/Mannequin22_Mannequin22_rot6d_pred.bvh" \
  --fbx "$exp/rig/processed/Mannequin22/Mannequin22.fbx" \
  --texture_fbx "$exp/rig/original/Box2Unimate_A_dense_seed42.fbx" \
  --out_blend "$out/${vid}_character.blend" --out_fbx "$out/${vid}_character.fbx" \
  "${render[@]}" 2>&1 | tee "$exp/logs/blender/$vid.log"
