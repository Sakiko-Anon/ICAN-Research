import bpy,sys,json,numpy as np
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--')+1])
bpy.ops.wm.open_mainfile(filepath=str(out/'xbot.blend'))
tgt=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
act=tgt.animation_data.action
for a in list(bpy.data.actions):
    if a != act: bpy.data.actions.remove(a,do_unlink=True)
meshes=[o for o in bpy.context.scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' and m.object==tgt for m in o.modifiers)]
bpy.ops.object.select_all(action='DESELECT')
for o in [tgt]+meshes:o.select_set(True)
bpy.context.view_layer.objects.active=tgt
bpy.ops.export_scene.gltf(filepath=str(out/'xbot_verified.glb'),use_selection=True,export_format='GLB',export_animations=True,export_animation_mode='ACTIVE_ACTIONS')
z=np.load(out/'xbot_canonical.npz'); names=z['names'].tolist(); poses=z['positions']
checks={}
for typ,fn in [('fbx','xbot.fbx'),('glb','xbot_verified.glb')]:
    bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.fps=30
    if typ=='fbx':bpy.ops.import_scene.fbx(filepath=str(out/fn))
    else:bpy.ops.import_scene.gltf(filepath=str(out/fn))
    rt=next(o for o in sc.objects if o.type=='ARMATURE')
    act=rt.animation_data.action; start,end=map(lambda n:round(float(n)),act.frame_range)
    assert end-start==370,(typ,start,end,act.name)
    p=[]
    for f in range(start,end+1):
        sc.frame_set(f);bpy.context.view_layer.update()
        p.append([list(rt.matrix_world@rt.pose.bones[k].head) for k in names])
    d=np.linalg.norm(np.asarray(p)-poses,axis=-1)
    assert np.isfinite(d).all()
    checks[typ]=dict(filename=fn,frames=end-start+1,joints=len(names),max_joint_head_delta=float(d.max()),rms_joint_head_delta=float(np.sqrt(np.mean(d*d))))
(out/'roundtrip_verified.json').write_text(json.dumps(checks,indent=2))
print(checks)
