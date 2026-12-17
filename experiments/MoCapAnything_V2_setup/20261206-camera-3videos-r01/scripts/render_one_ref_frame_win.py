import bpy, sys
argv = sys.argv[sys.argv.index("--")+1:]
fbx, out_png = argv[:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
bpy.ops.object.camera_add(location=(2.2, -2.2, 1.6))
cam = bpy.context.object
cam.rotation_euler = (1.1, 0.0, 0.8)
bpy.context.scene.camera = cam
bpy.ops.object.light_add(type='SUN', location=(3, -2, 5))
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.filepath = out_png
scene.frame_set(1)
bpy.ops.render.render(write_still=True)
print("WROTE", out_png)
