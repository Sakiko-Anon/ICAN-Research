import bpy,json,sys
from pathlib import Path
run=Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(run/'inputs/SheepChain/Sheep.glb'))
obj=next(o for o in bpy.context.scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers))
floor=min((obj.matrix_world@v.co).z for v in obj.data.vertices)
(run/'logs/rest_floor.json').write_text(json.dumps(dict(mesh=obj.name,rest_floor_blender_z=floor)))