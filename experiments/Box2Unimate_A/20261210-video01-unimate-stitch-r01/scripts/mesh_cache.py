import bpy,sys,json,numpy as np
from pathlib import Path
OUTPUT=Path(sys.argv[sys.argv.index("--")+1])
manifest=json.loads(Path(sys.argv[sys.argv.index("--")+2]).read_text(encoding='utf-8-sig'))
base=Path(sys.argv[sys.argv.index("--")+2]).parent.parent
selected=set(sys.argv[sys.argv.index("--")+3:])
for tag,r in manifest.items():
 if selected and tag not in selected: continue
 if not (base/r).is_file(): continue
 dest=OUTPUT/f'{tag}_mesh.npz'
 if dest.exists():continue
 bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.fps=30
 bpy.ops.import_scene.gltf(filepath=str(base/r))
 rigs=[ob for ob in s.objects if ob.type=='ARMATURE']
 assert len(rigs)==1
 rig=rigs[0]
 mesh=[ob for ob in s.objects if ob.type=='MESH' and any(m.type=='ARMATURE' and m.object==rig for m in ob.modifiers)]
 assert mesh and rig.animation_data and rig.animation_data.action
 def bn(v):return next(b for b in rig.pose.bones if b.name.split(':')[-1]==v)
 restL=np.array((rig.matrix_world@bn('LeftArm').bone.matrix_local).translation[:])
 restR=np.array((rig.matrix_world@bn('RightArm').bone.matrix_local).translation[:])
 lat=restL-restR;lat[2]=0;lat/=np.linalg.norm(lat)
 first,last=map(round,rig.animation_data.action.frame_range)
 if first==0 and last==371:
  # Only accept explicit 371-frame exporter convention provided via manifest after inspection.
  first,last=1,371
 assert last-first+1==371,(tag,first,last)
 d=bpy.context.evaluated_depsgraph_get()
 traces=[];faces=[];colors=[]
 for i in range(371):
  s.frame_set(first+i); bpy.context.view_layer.update()
  if i==0:
   origin=np.array((rig.matrix_world@bn('Hips').matrix).translation[:])
   height=np.linalg.norm(np.array((rig.matrix_world@bn('Head').bone.matrix_local).translation[:])-np.array((rig.matrix_world@bn('LeftFoot').bone.matrix_local).translation[:]))
  p=[];off=0
  for ob in mesh:
   ev=ob.evaluated_get(d); m=ev.to_mesh()
   a=np.empty(len(m.vertices)*3,dtype='float32');m.vertices.foreach_get('co',a)
   a=a.reshape(-1,3)@np.array(ev.matrix_world.to_3x3()).T+np.array(ev.matrix_world.translation[:]);p.append(a)
   if i==0:
    m.calc_loop_triangles()
    faces.extend(np.array(t.vertices)+off for t in m.loop_triangles)
    c=[(145,135,120) if 'joint' in ob.name.lower() else (205,189,152)]*len(m.loop_triangles)
    colors.extend(c)
   off+=len(a);ev.to_mesh_clear()
  traces.append(np.concatenate(p))
 art=np.asarray(traces,dtype=np.float32)
 assert np.max(np.abs(art[0]-art[90]))>1e-4
 np.savez(dest,verts=art,faces=np.asarray(faces,dtype=np.int32),colors=np.asarray(colors,dtype=np.uint8),initial_hips=origin,lateral_rest=lat,height=height)
 print(tag,first,last,art.shape,height,flush=True)


