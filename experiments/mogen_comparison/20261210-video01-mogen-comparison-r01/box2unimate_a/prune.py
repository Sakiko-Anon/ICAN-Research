import bpy,sys
from pathlib import Path
src,out=sys.argv[sys.argv.index("--")+1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(Path(src).resolve()))
a=next(o for o in bpy.context.scene.objects if o.type=="ARMATURE")
weights={m.vertex_groups[g.group].name for m in bpy.context.scene.objects if m.type=="MESH" and any(mod.type=="ARMATURE" and mod.object==a for mod in m.modifiers) for v in m.data.vertices for g in v.groups if g.weight>0}
a.animation_data_clear()
bpy.context.view_layer.objects.active=a
bpy.ops.object.mode_set(mode="EDIT")
bs=a.data.edit_bones
for b in list(bs):
    if b.name not in weights:
        assert not b.children,b.name
        bs.remove(b)
bpy.ops.object.mode_set(mode="OBJECT")
assert len(a.data.bones)==52
bpy.ops.export_scene.fbx(filepath=str(Path(out).resolve()),add_leaf_bones=False,bake_anim=False)
