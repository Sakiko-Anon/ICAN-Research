# Blender script: audit an FBX for bones, mesh, weights
import bpy, json, sys
from pathlib import Path

argv = sys.argv
argv = argv[argv.index("--")+1:] if "--" in argv else []
fbx = argv[0]
out = Path(argv[1])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)

armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
report = {
  "fbx": fbx,
  "armature_count": len(armatures),
  "mesh_count": len(meshes),
  "armatures": [],
  "meshes": [],
}
for arm in armatures:
    bones = []
    for b in arm.data.bones:
        bones.append({
          "name": b.name,
          "parent": b.parent.name if b.parent else None,
          "head_local": list(b.head_local),
          "tail_local": list(b.tail_local),
        })
    report["armatures"].append({"name": arm.name, "bone_count": len(bones), "bones": bones})

for me in meshes:
    vg = [g.name for g in me.vertex_groups]
    # zero-weight leaf candidates: bones with no vertex group
    report["meshes"].append({
      "name": me.name,
      "verts": len(me.data.vertices),
      "vertex_groups": vg,
      "vertex_group_count": len(vg),
    })

# animation presence
actions = [a.name for a in bpy.data.actions]
report["actions"] = actions
report["frame_range"] = [int(bpy.context.scene.frame_start), int(bpy.context.scene.frame_end)]

out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("WROTE", out)
print("armatures", report["armature_count"], "meshes", report["mesh_count"], "bones", report["armatures"][0]["bone_count"] if report["armatures"] else 0)
