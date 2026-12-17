import bpy, sys, json
from pathlib import Path
asset, out = map(Path, sys.argv[sys.argv.index("--")+1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(asset.resolve()))
arms=[o for o in bpy.context.scene.objects if o.type=="ARMATURE"]
assert len(arms)==1
arm=arms[0]
weights=set()
for mesh in bpy.context.scene.objects:
    if mesh.type!="MESH" or not any(m.type=="ARMATURE" and m.object==arm for m in mesh.modifiers): continue
    weights |= {mesh.vertex_groups[g.group].name for v in mesh.data.vertices for g in v.groups if g.weight>0}
bones=[b for b in arm.data.bones if b.name in weights]
assert len(bones)==52, [b.name for b in bones]
names=[b.name for b in bones]
def joint(b):
    p=arm.matrix_world@b.head_local
    return [p.x,p.z,-p.y]
def parent(b):
    p=b.parent
    while p and p.name not in names:p=p.parent
    return -1 if p is None else names.index(p.name)
out.write_text(json.dumps(dict(names=names,parents=[parent(b) for b in bones],rest=[joint(b) for b in bones],asset=str(asset),basis="Blender world [x,z,-y]"),indent=2))
