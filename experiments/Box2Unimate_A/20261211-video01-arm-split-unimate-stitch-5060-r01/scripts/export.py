import bpy,sys,json
import numpy as np
from mathutils import Matrix,Quaternion
from pathlib import Path
D=Path(__file__).resolve().parents[1]
HISTORY=D.parents[2]/"experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a"
C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
def arm():
    return next(x for x in bpy.context.scene.objects if x.type=="ARMATURE")
def points(a,names):
    return np.asarray([(a.matrix_world@a.pose.bones[n].matrix).translation[:] for n in names])
def export(tag):
    folder=D/tag
    z=np.load(folder/"motion.npz");pos=z["global_positions"];parents=z["parents"];names=z["joint_names"].tolist()
    scales=z["scale_to_frozen"]
    rst=np.load(HISTORY/"rig52/cond.npy",allow_pickle=True).item()["XBot52"]
    assert pos.shape==(371,52,3) and int(z["fps"])==30 and np.isfinite(pos).all()
    reset();bpy.ops.import_scene.gltf(filepath=str(HISTORY/"rig52/XBot52.glb"));a=arm();a.animation_data_clear()
    assert len(a.pose.bones)==52
    for obj in bpy.context.scene.objects:
        if obj.parent is None:obj.matrix_world=Matrix.Scale(float(scales),4)@obj.matrix_world
    bpy.context.view_layer.update()
    b=[a.pose.bones[name] for name in names]
    # Infer canonical GLB->Blender world coordinate transform from named rest heads.
    orig=np.asarray(rst["tpos_first_frame"]); dest=np.asarray([(a.matrix_world@x.bone.matrix_local).translation[:] for x in b])
    u,s,vt=np.linalg.svd((orig-orig.mean(0)).T@(dest-dest.mean(0)));basis=u@vt
    assert np.linalg.det(basis)>0
    sc=s.sum()/((orig-orig.mean(0))**2).sum()
    offset=dest.mean(0)-sc*orig.mean(0)@basis
    err=float(np.max(abs(sc*orig@basis+offset-dest)));assert err<1e-4,err
    expected=sc*pos@basis+offset
    q=z["local_rotations"]; world_to_arm=a.matrix_world.inverted()
    rest=[(a.matrix_world@x.bone.matrix_local).to_3x3().normalized() for x in b]
    qs=Matrix(basis.T.tolist())
    scene=bpy.context.scene;scene.render.fps=30;scene.frame_start=1;scene.frame_end=len(pos)
    for t in range(len(pos)):
        scene.frame_set(t+1); glob=[]
        for j,x in enumerate(b):
            g=Quaternion(q[t,j].tolist()).to_matrix()
            if parents[j]>=0:g=glob[parents[j]]@g
            glob.append(g)
            W=Matrix((float(sc)*np.asarray(qs@g@qs.inverted()@rest[j])).tolist()).to_4x4();W.translation=expected[t,j]
            x.rotation_mode="QUATERNION";x.matrix=world_to_arm@W
            # Evaluate parent chain before applying the next absolute transform.
            bpy.context.view_layer.update()
            for key in ("location","rotation_quaternion","scale"):x.keyframe_insert(key,frame=t+1,group=x.name)
    pre=[]
    for t in range(len(pos)):
        scene.frame_set(t+1);pre.append(points(a,names))
    p=np.asarray(pre)
    assert np.max(abs(p-expected))<1e-3,np.max(abs(p-expected))
    bpy.ops.export_scene.gltf(filepath=str(folder/"motion.glb"),export_format="GLB",export_animations=True)
    bpy.ops.export_scene.fbx(filepath=str(folder/"motion.fbx"),add_leaf_bones=False,bake_anim_use_nla_strips=False,bake_anim_use_all_actions=False,bake_anim_simplify_factor=0)
    errors={}; action_ranges={}; topology={}; direct_errors={}
    for ext in ("glb","fbx"):
        reset();scene=bpy.context.scene;scene.render.fps=30
        if ext=="glb":bpy.ops.import_scene.gltf(filepath=str(folder/"motion.glb"))
        else:bpy.ops.import_scene.fbx(filepath=str(folder/"motion.fbx"),anim_offset=0)
        a=arm();assert len(a.pose.bones)==52
        action=a.animation_data.action
        first,last=map(round,action.frame_range)
        assert (first,last)==(1,len(pos)),(ext,first,last)
        assert scene.render.fps==30
        action_ranges[ext]=[first,last]
        topology[ext]=all((a.pose.bones[n].parent.name if a.pose.bones[n].parent else None)==(names[parents[j]] if parents[j]>=0 else None) for j,n in enumerate(names))
        assert topology[ext],ext
        result=[]
        for t in range(len(pos)):
            scene.frame_set(t+1);result.append(points(a,names))
        arr=np.asarray(result); errors[ext]=float(np.max(np.linalg.norm(arr-p,axis=-1)))
        assert np.isfinite(arr).all()
        direct_errors[ext]=float(np.max(np.linalg.norm(arr-expected,axis=-1)))
        proxy=np.load(D/"inputs/motion.npz")
        np.savez(folder/f"readback_{ext}.npz",global_positions=arr,joint_names=names,parents=parents,wrist_proxy=(sc*proxy["global_positions"][:len(pos),names.index("mixamorig:LeftHand")]@basis+offset),valid_wrist=proxy["valid"][:len(pos)],fps=30,source_indices=np.arange(len(pos)),local_rotations=q,scale_to_frozen=scales/sc)
    result=dict(frames=len(pos),joints=52,errors=errors,canonical_rest_max=err,action_ranges=action_ranges,topology=topology,direct_errors=direct_errors,fps=30,tolerance=.001,pass_roundtrip=max(*errors.values(),*direct_errors.values())<.001)
    (folder/"export_verification.json").write_text(json.dumps(result,indent=2));print(result,flush=True)
    assert result["pass_roundtrip"],result
for name in sys.argv[sys.argv.index("--")+1:]:export(name)
