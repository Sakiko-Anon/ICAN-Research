#!/usr/bin/env bash
set -eo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
BL='/mnt/c/Program Files/Blender Foundation/Blender 4.5/blender.exe'
echo "BL=$BL"
ls -la "$BL"
"$BL" --version | head -5
"$BL" -b -P "$EXP/scripts/blender_rig_audit.py" -- \
  "$EXP/rig/original/Superhero_Male_FullBody.fbx" \
  "$EXP/rig/RIG_AUDIT_superhero.json"
"$BL" -b -P "$EXP/scripts/blender_rig_audit.py" -- \
  "$EXP/rig/original/Box2Unimate_A_dense_seed42.fbx" \
  "$EXP/rig/RIG_AUDIT_box2.json"
python3 <<'PY'
import json
from pathlib import Path
exp=Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/rig")
for n in ["RIG_AUDIT_superhero.json","RIG_AUDIT_box2.json"]:
    p=exp/n
    d=json.loads(p.read_text())
    print("====", n)
    print("armatures", d["armature_count"], "meshes", d["mesh_count"], "actions", d["actions"])
    for a in d["armatures"]:
        print("bones", a["bone_count"], "names", [b["name"] for b in a["bones"]])
    for m in d["meshes"]:
        print("mesh", m["name"], "verts", m["verts"], "vgroups", m["vertex_group_count"])
PY
