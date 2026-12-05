"""Save and reopen paired Blender playback scenes. Validate root motion against the GLB evaluation."""
import bpy
import json
import numpy as np
from mathutils import Vector
from pathlib import Path
run=Path(__file__).resolve().parents[1]
geom=run/'outputs/geometry'
out=run/'outputs/scenes'
out.mkdir(exist_ok=True)
direction=Vector((3,-1.3,1)).normalized()
right=Vector((0,0,1)).cross(direction).normalized()
up=direction.cross(right).normalized()
pairs={
    'Cow_walk_43':['Cow_walk_forward_base_43','Cow_walk_forward_chain_43'],
    'Pig_turn_43':['Pig_turn_around_base_43','Pig_turn_around_prompt_43'],
    'Sheep_jump_42':['Sheep_jump_up_old_42','Sheep_jump_up_roottrack_42'],
    'Sheep_jump_43':['Sheep_jump_up_base_43','Sheep_jump_up_roottrack_43'],
}
if (geom/'Sheep_jump_up_chaintrack_42.npz').exists():
    pairs['Sheep_chain_track_42']=['Sheep_jump_up_roottrack_42','Sheep_jump_up_chaintrack_42']
for seed in (42,43):
    original='old' if seed==42 else 'base'
    pairs['Sheep_final_'+str(seed)]=[f'Sheep_jump_up_{original}_{seed}',f'Sheep_jump_up_chaintrack_{seed}']
validation={}
for name,tags in pairs.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=30;scene.frame_start=0;scene.frame_end=59
    points=[];refs=[]
    for tag in tags:
        data=np.load(geom/(tag+'.npz'))
        v=data['vertices'].reshape(-1,3)
        lo=v.min(0);hi=v.max(0)
        points.append(np.array([[i,j,k] for i in [lo[0],hi[0]] for j in [lo[1],hi[1]] for k in [lo[2],hi[2]]]))
        root=data['heads'][:,list(data['names']).index('root')]
        refs.append((str(data['glb']),root))
    width=max(np.ptp(p@np.array(right)) for p in points)+0.3
    checks=[]
    for idx,(tag,(glb,root)) in enumerate(zip(tags,refs)):
        before=set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=glb)
        objs=list(set(scene.objects)-before)
        arm=next(o for o in objs if o.type=='ARMATURE')
        arm.name=tag
        group=bpy.data.objects.new(('A ' if idx==0 else 'B ')+tag,None)
        scene.collection.objects.link(group)
        for obj in objs:
            if obj.parent is None: obj.parent=group
        delta=(idx-0.5)*width
        group.location=delta*right
        points[idx]+=np.array(group.location)
        checks.append((arm.name,root+np.array(group.location)))
    allpts=np.concatenate(points)
    center=Vector((allpts.min(0)+allpts.max(0))/2)
    bpy.ops.object.camera_add(location=center+8*direction)
    camera=bpy.context.object
    camera.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
    camera.data.type='ORTHO'
    camera.data.ortho_scale=max(np.ptp(allpts@right)*1.1,np.ptp(allpts@up)*1.9)
    scene.camera=camera
    scene.render.resolution_x=1280;scene.render.resolution_y=720
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.color_type='MATERIAL';scene.display.shading.light='STUDIO'
    for obj in scene.objects:
        if obj.type in ('ARMATURE','EMPTY'): obj.hide_render=False
        obj.select_set(False)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active
                space.region_3d.view_perspective='CAMERA'
                space.overlay.show_overlays=False
                space.shading.color_type='MATERIAL'
    scene.frame_set(0)
    path=out/(name+'.blend')
    if path.exists(): raise FileExistsError(path)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    bpy.ops.wm.open_mainfile(filepath=str(path))
    scene=bpy.context.scene
    err=0.
    for f in range(60):
        scene.frame_set(f)
        for armname,expected in checks:
            arm=scene.objects[armname]
            observed=np.array(arm.matrix_world@arm.pose.bones['root'].head)
            err=max(err,float(np.max(np.abs(observed-expected[f]))))
    assert err<0.0001,(name,err)
    validation[name]=dict(tags=tags,frames=60,fps=scene.render.fps,max_root_reopen_error=err)
(out/'reopen.json').write_text(json.dumps(validation,indent=2))