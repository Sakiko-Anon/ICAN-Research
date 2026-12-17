import bpy, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
fbx, out_png = argv[:2]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)

# Compute world-space mesh bounding box
min_co = Vector((1e9, 1e9, 1e9))
max_co = Vector((-1e9, -1e9, -1e9))
for obj in bpy.data.objects:
    if obj.type == 'MESH':
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            min_co = Vector((min(min_co[i], w[i]) for i in range(3)))
            max_co = Vector((max(max_co[i], w[i]) for i in range(3)))

center = (min_co + max_co) * 0.5
height = max((max_co - min_co).length, 1.0)

bpy.ops.object.camera_add(location=(center.x + 1.4, center.y - 2.4, center.z + 0.3))
cam = bpy.context.object
direction = center - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.camera = cam

bpy.ops.object.light_add(type='SUN', location=(3, -3, 5))
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.filepath = out_png
scene.frame_set(1)
bpy.ops.render.render(write_still=True)
print("WROTE", out_png, "center=", tuple(center))
