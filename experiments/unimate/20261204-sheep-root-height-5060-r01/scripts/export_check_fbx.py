from pathlib import Path
import json
import bpy
from mathutils import Vector
run = Path(__file__).resolve().parents[1]
target = run / 'exports' / 'fbx'
target.mkdir(exist_ok=True)
data = {}
def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    if path.suffix == '.glb':
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        bpy.ops.import_scene.fbx(filepath=str(path))
    assert len([o for o in bpy.context.scene.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers)]) == 1
    arm, = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE' and o.animation_data and o.animation_data.action]
    start, end = (round(x) for x in arm.animation_data.action.frame_range)
    assert end - start + 1 == 60, (path, start, end)
    return arm, start
def roots(arm, start):
    result = []
    for f in range(60):
        bpy.context.scene.frame_set(start + f)
        result.append(arm.matrix_world @ arm.pose.bones['root'].head)
    return result
for seed in (42, 43):
    tag = f'h_{seed}'
    src = run / 'exports' / 'glb' / tag / f'Sheep-{tag}-rep_0-0.glb'
    dst = target / (src.stem + '.fbx')
    arm, start = load(src)
    before = roots(arm, start)
    bpy.context.scene.frame_start = start
    bpy.context.scene.frame_end = start + 59
    if not dst.exists():
        bpy.ops.export_scene.fbx(filepath=str(dst), add_leaf_bones=False,
            bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
            bake_anim_simplify_factor=0.0, path_mode='COPY', embed_textures=True)
    arm, start = load(dst)
    after = roots(arm, start)
    error = max((a-b).length for a,b in zip(before,after))
    assert error < 1e-3, (tag,error)
    data[tag] = {'frames':60, 'fps':30, 'glb_to_fbx_root_head_world_max_delta':error, 'fbx':str(dst)}
(target / 'roundtrip.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
