from pathlib import Path
import bpy, csv, hashlib, json, sys
import numpy as np
p=Path(sys.argv[sys.argv.index('--')+1])
records=[]
for folder in sorted((p/'paired').glob('rank*')):
    rank=folder.name[:6]
    asset=p/'stitched/xbot' if rank=='rank01' else p/'median_assets' if rank=='rank06' else folder/'assets'
    if rank=='rank01':
        results=json.loads((asset/'roundtrip_verified.json').read_text())
    else:
        results=json.loads((asset/'retarget_audit.json').read_text())['checks']
    ref=np.load(folder/'xbot/xbot_canonical.npz')
    ref_names=set(ref['names'].tolist())
    assert len(ref_names)==52
    ref_recompute=np.load(asset/'xbot_canonical.npz')
    assert np.allclose(ref_recompute['positions'],ref['positions'],rtol=0,atol=1e-5)
    for ext in ('fbx','glb'):
        fp=asset/(('xbot_verified.glb' if ext=='glb' and rank=='rank01' else f'xbot.{ext}'))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene=bpy.context.scene; scene.render.fps=30
        if ext=='fbx': bpy.ops.import_scene.fbx(filepath=str(fp))
        else: bpy.ops.import_scene.gltf(filepath=str(fp))
        arm=next(o for o in scene.objects if o.type=='ARMATURE')
        meshes=[o for o in scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' and m.object==arm for m in o.modifiers)]
        names=set()
        for o in meshes:
            g={j.index:j.name for j in o.vertex_groups}
            names.update(g[j.group] for v in o.data.vertices for j in v.groups if j.weight>0 and j.group in g)
        start,end=map(lambda x:round(float(x)),arm.animation_data.action.frame_range)
        ok=names==ref_names and end-start==370 and results[ext]['max_joint_head_delta']<.001
        row=dict(pair=folder.name,format=ext,asset=fp.relative_to(p).as_posix(),sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),frames=end-start+1,fps=30,positive_weight_joints=len(names),same_set=names==ref_names,max_joint_head_delta=results[ext]['max_joint_head_delta'],status='PASS' if ok else 'FAIL')
        records.append(row)
        print(row,flush=True)
with (p/'paired_assets_verification.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,list(records[0]))
    wr.writeheader();wr.writerows(records)
assert len(records)==20 and all(r['status']=='PASS' for r in records)
