import bpy,sys,json, math
from pathlib import Path
import numpy as np
from mathutils import Vector, Matrix
model, bvh, out=map(Path,sys.argv[sys.argv.index('--')+1:][:3])
out.mkdir(exist_ok=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(model))
tgt=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
tgt.animation_data_clear()
meshes=[o for o in bpy.context.scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' and m.object==tgt for m in o.modifiers)]
names_weighted=set()
for o in meshes:
    groups={g.index:g.name for g in o.vertex_groups}
    names_weighted.update(groups[g.group] for v in o.data.vertices for g in v.groups if g.weight>0 and g.group in groups)
names=[b.name for b in tgt.data.bones if b.name in names_weighted]
assert len(names)==52,len(names)
parents=[]
for n in names:
    p=tgt.data.bones[n].parent
    while p and p.name not in names:p=p.parent
    parents.append(names.index(p.name) if p else -1)
mapping={'Hips':'Hips','Spine':'Spine','Spine1':'Spine1','Spine2':'Spine2','Neck':'Neck','Head':'Head'}
for side in ('Left','Right'):
    for n in ['Shoulder','Arm','ForeArm','Hand','UpLeg','Leg','Foot']: mapping[side+n]=side+n
    mapping[side+'Toe']=side+'ToeBase'
short=lambda n:n.split(':')[-1]
short_to_full={short(n):n for n in tgt.pose.bones.keys()}
mapping={src:short_to_full[dst] for src,dst in mapping.items()}
before=set(bpy.context.scene.objects)
bpy.ops.import_anim.bvh(filepath=str(bvh),axis_forward='-Z',axis_up='Y',rotate_mode='QUATERNION',frame_start=1)
src=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE' and o not in before)
sc=bpy.context.scene; sc.render.fps=30;sc.frame_start=1;sc.frame_end=371
assert len(src.animation_data.action.fcurves)>0
assert tuple(map(int,src.animation_data.action.frame_range))==(1,371)
si={k:src.matrix_world @ src.data.bones[k].matrix_local for k in mapping}
ti={k:tgt.matrix_world @ tgt.data.bones[n].matrix_local for k,n in mapping.items()}
def span(rest,k):return (rest['Hips'].translation-rest[k].translation).length
ratio=.5*sum(span(ti,k)/span(si,k) for k in ['LeftFoot','RightFoot'])
source_rest_width=(si['LeftArm'].translation-si['RightArm'].translation)
target_rest_width=(ti['LeftArm'].translation-ti['RightArm'].translation)
# Align left-right rest axes in the ground plane; this preserves handedness and matches orientation.
a=math.atan2(source_rest_width.y,source_rest_width.x); b=math.atan2(target_rest_width.y,target_rest_width.x)
world_align=Matrix.Rotation(b-a,3,'Z').to_quaternion()
def sw(k):return src.matrix_world @ src.pose.bones[k].matrix
def tw(k):return tgt.matrix_world @ tgt.pose.bones[k].matrix
sc.frame_set(1); initial_src=sw('Hips').translation.copy()
# Preserve vertical root change and calibrate frame-one vertical offset using feet.
src_floor=min(sw(k).translation.z for k in ['LeftFoot','RightFoot'])
tgt_floor=min(ti[k].translation.z for k in ['LeftFoot','RightFoot'])
origin=ti['Hips'].translation.copy();origin.z=tgt_floor+(initial_src.z-src_floor)*ratio
ordered=sorted(mapping,key=lambda k:len(tgt.data.bones[mapping[k]].parent_recursive))
last={}
for f in range(1,372):
    sc.frame_set(f); bpy.context.view_layer.update()
    for k in ordered:
        pb=tgt.pose.bones[mapping[k]];pb.rotation_mode='QUATERNION'
        old=tgt.matrix_world @ pb.matrix
        delta=sw(k).to_quaternion() @ si[k].to_quaternion().inverted()
        rot=world_align @ delta @ world_align.inverted() @ ti[k].to_quaternion()
        loc=origin+ratio*(world_align @ (sw('Hips').translation-initial_src)) if k=='Hips' else old.translation
        # Rigid retarget: transfer rotation in world space while retaining target offsets.
        desired=Matrix.LocRotScale(loc,rot,old.to_scale())
        pb.matrix=tgt.matrix_world.inverted() @ desired
        if k!='Hips':pb.location=(0,0,0)
        pb.scale=(1,1,1)
        q=pb.rotation_quaternion.copy()
        if k in last and q.dot(last[k])<0:q.negate();pb.rotation_quaternion=q
        last[k]=q.copy()
        pb.keyframe_insert('rotation_quaternion',frame=f,group=pb.name)
        if k=='Hips':pb.keyframe_insert('location',frame=f,group=pb.name)
        bpy.context.view_layer.update()
action=tgt.animation_data.action
for fc in action.fcurves:
    for k in fc.keyframe_points:k.interpolation='LINEAR'
bpy.data.objects.remove(src,do_unlink=True)
def gather(obj,names,first=1):
    ps=[];qs=[]
    for f in range(first,first+371):
        sc=bpy.context.scene;sc.frame_set(f);bpy.context.view_layer.update()
        ps.append([list(obj.matrix_world@obj.pose.bones[k].head) for k in names])
        qs.append([list(obj.pose.bones[k].rotation_quaternion) for k in names])
    return np.asarray(ps),np.asarray(qs)
poses,quat=gather(tgt,names)
assert np.isfinite(poses).all() and np.max(np.abs(poses[0]-poses[180]))>0.001
np.savez_compressed(out/'xbot_canonical.npz',positions=poses,names=np.asarray(names),parents=np.asarray(parents),quaternions=quat,fps=30,source_frame=np.arange(371))
sc.frame_set(1)
if '--arrays-only' in sys.argv: raise SystemExit(0)
for other in list(bpy.data.actions):
    if other != action: bpy.data.actions.remove(other,do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'xbot.blend'))
bpy.ops.object.select_all(action='DESELECT')
for o in [tgt]+meshes:o.select_set(True)
bpy.context.view_layer.objects.active=tgt
bpy.ops.export_scene.fbx(filepath=str(out/'xbot.fbx'),use_selection=True,bake_anim=True,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,add_leaf_bones=False,bake_anim_simplify_factor=0)
bpy.ops.export_scene.gltf(filepath=str(out/'xbot.glb'),use_selection=True,export_format='GLB',export_animations=True,export_animation_mode='ACTIVE_ACTIONS')
checks={}
for typ in ['fbx','glb']:
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.context.scene.render.fps=30
    if typ=='fbx':bpy.ops.import_scene.fbx(filepath=str(out/'xbot.fbx'))
    else:bpy.ops.import_scene.gltf(filepath=str(out/'xbot.glb'))
    rt=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    assert rt.animation_data and rt.animation_data.action
    act=rt.animation_data.action; start,end=map(lambda z:round(float(z)),act.frame_range)
    assert end-start==370,(typ,start,end)
    p,q=gather(rt,names,start)
    d=np.linalg.norm(p-poses,axis=-1)
    checks[typ]={'frames':end-start+1,'finite':bool(np.isfinite(p).all()),'max_joint_head_delta':float(d.max()),'rms_joint_head_delta':float(np.sqrt(np.mean(d*d))),'animated_curve_count':sum(len(c.keyframe_points)>1 for c in act.fcurves)}
    assert np.isfinite(p).all() and checks[typ]['animated_curve_count']>0
(out/'retarget_audit.json').write_text(json.dumps(dict(scale=ratio,rest_yaw_degrees=math.degrees(b-a),joints=52,fps=30,frames=371,mapped=mapping,checks=checks,axes='Blender world Z-up; preserve root; units native X-Bot'),indent=2))
print(checks)


