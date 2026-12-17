#!/usr/bin/env bash
set -eo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
WIN_BL='C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'
# Convert paths to Windows for Blender
script=$(wslpath -m "$EXP/scripts/blender_rig_audit.py")
fbx1=$(wslpath -m "$EXP/rig/original/Superhero_Male_FullBody.fbx")
out1=$(wslpath -m "$EXP/rig/RIG_AUDIT_superhero.json")
fbx2=$(wslpath -m "$EXP/rig/original/Box2Unimate_A_dense_seed42.fbx")
out2=$(wslpath -m "$EXP/rig/RIG_AUDIT_box2.json")
echo "script=$script"
# Prefer powershell
powershell.exe -NoProfile -Command "& '$WIN_BL' --version" | head -10
powershell.exe -NoProfile -Command "& '$WIN_BL' -b -P '$script' -- '$fbx1' '$out1'"
powershell.exe -NoProfile -Command "& '$WIN_BL' -b -P '$script' -- '$fbx2' '$out2'"
ls -la "$EXP/rig"/RIG_AUDIT_*.json
python3 <<'PY'
import json
from pathlib import Path
exp=Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/rig")
for n in ["RIG_AUDIT_superhero.json","RIG_AUDIT_box2.json"]:
    p=exp/n
    d=json.loads(p.read_text(encoding='utf-8'))
    print("====", n)
    print("armatures", d["armature_count"], "meshes", d["mesh_count"], "actions", d["actions"])
    for a in d["armatures"]:
        print("bones", a["bone_count"])
        print("names", [b["name"] for b in a["bones"]])
    for m in d["meshes"]:
        print("mesh", m["name"], "verts", m["verts"], "vgroups", m["vertex_group_count"])
PY
