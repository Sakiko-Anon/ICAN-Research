import bpy, sys
from pathlib import Path
argv = sys.argv[sys.argv.index("--")+1:]
src, base_out, motion_out = argv[:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)
# Always keep animation on both exports. Base keeps a short 1..2 frame bake so fix_fbx has an action.
# Motion keeps full animation.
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
# For base: keep action but truncate scene to frames 1-2
bpy.context.scene.frame_start = 1
bpy.context.scene.frame_end = 2
bpy.context.scene.frame_set(1)
bpy.ops.export_scene.fbx(
    filepath=base_out,
    use_selection=False,
    add_leaf_bones=False,
    bake_anim=True,
    bake_anim_use_all_bones=True,
    bake_anim_use_nla_strips=False,
    bake_anim_use_all_actions=True,
    bake_anim_force_startend_keying=True,
)
print("EXPORTED_V2", base_out, motion_out)
