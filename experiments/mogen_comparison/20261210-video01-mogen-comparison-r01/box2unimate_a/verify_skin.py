import bpy,sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
tags=sys.argv[sys.argv.index("--")+1:]
results={}
for tag in tags:
    base=D/tag
    expect=set(np.load(base/"motion.npz")["joint_names"].tolist())
    out={}
    for ext in ("glb","fbx"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene=bpy.context.scene
        scene.render.fps=30
        path=str(base/f"motion.{ext}")
        if ext=="glb":bpy.ops.import_scene.gltf(filepath=path)
        else:bpy.ops.import_scene.fbx(filepath=path,anim_offset=0)
        arm=next(a for a in scene.objects if a.type=="ARMATURE")
        assert len(arm.pose.bones)==52 and {p.name for p in arm.pose.bones}==expect
        w=set();meshes=[]
        for m in scene.objects:
            if m.type!="MESH" or not any(s.type=="ARMATURE" and s.object==arm for s in m.modifiers):continue
            assert len(m.data.vertices)>0 and len(m.data.polygons)>0
            a={m.vertex_groups[g.group].name for v in m.data.vertices for g in v.groups if g.weight>0}
            w.update(a)
            meshes.append(dict(name=m.name,vertices=len(m.data.vertices),faces=len(m.data.polygons),positive_groups=len(a),materials=len(m.data.materials)))
        assert meshes and w==expect,(tag,ext,expect-w,w-expect)
        acts=[x for x in bpy.data.actions if not x.name.endswith("Mat")]
        assert acts
        time=min(a.frame_range[0] for a in acts),max(a.frame_range[1] for a in acts)
        assert np.allclose(time,[1,371],atol=1e-2),(tag,ext,time)
        def pts(i):
            scene.frame_set(i)
            return np.array([(arm.matrix_world@arm.pose.bones[n].matrix).translation for n in sorted(w)])
        motion=float(np.max(np.abs(pts(116)-pts(1))))
        assert motion>1e-3
        out[ext]=dict(positive_weight_joint_count=len(w),joint_names=sorted(w),meshes=meshes,action_frame_range=time,verified_fps=30,sampled_pose_change=motion)
    results[tag]=out
    print(tag,[(k,v["positive_weight_joint_count"]) for k,v in out.items()],flush=True)
    (base/"skin_verification.json").write_text(json.dumps(out,indent=2))
