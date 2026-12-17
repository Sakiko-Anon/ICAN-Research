import bpy, sys
from pathlib import Path
argv = sys.argv[sys.argv.index("--")+1:]
src, rest_out, motion_out = argv[:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)
# Export motion as-is (keep animation)
bpy.ops.export_scene.fbx(
    filepath=motion_out,
    use_selection=False,
    add_leaf_bones=False,
    bake_anim=True,
    bake_anim_use_all_bones=True,
    bake_anim_use_nla_strips=False,
    bake_anim_use_all_actions=True,
    bake_anim_force_startend_keying=True,
)
# Clear animation for rest/base export: set frame 1 and strip actions
bpy.context.scene.frame_set(1)
for obj in bpy.data.objects:
    if obj.animation_data:
        obj.animation_data_clear()
for act in list(bpy.data.actions):
    bpy.data.actions.remove(act)
bpy.ops.export_scene.fbx(
    filepath=rest_out,
    use_selection=False,
    add_leaf_bones=False,
    bake_anim=False,
)
print("EXPORTED", rest_out, motion_out)
