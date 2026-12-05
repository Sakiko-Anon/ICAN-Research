"""Blender 4.0.2 background audit. Collect skinned geometry and named joints at 30fps."""
import bpy
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
run = Path(__file__).resolve().parents[1]
project = run.parents[2]
old = project / "unimate/UniMate_Local/artifacts/farm_animals"
cache = run / "outputs/geometry"
cache.mkdir(exist_ok=True)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if "--sources" in sys.argv:
    audit = {}
    for animal in ["Cow","Pig","Sheep","Horse"]:
        path = project / f"provided_models/Farm Animal Pack/Blends/{animal}.blend"
        bpy.ops.wm.open_mainfile(filepath=str(path))
        arm = next(o for o in bpy.context.scene.objects if o.type=="ARMATURE")
        rec = {"file":str(path),"sha256":digest(path),"constraints":[], "actions":{}}
        for b in arm.pose.bones:
            for c in b.constraints:
                rec["constraints"].append([b.name,c.type,getattr(c,"subtarget",None),getattr(c,"chain_count",None),float(c.influence)])
        for act in bpy.data.actions:
            chans = [fc.data_path for fc in act.fcurves if "Foot." in fc.data_path and fc.data_path.endswith("location")]
            rec["actions"][act.name] = {"range":list(act.frame_range),"foot_location_channels":sorted(set(chans))}
        audit[animal]=rec
    (run/"logs/source_audit.json").write_text(json.dumps(audit,indent=2))
def extract(label,animal,glb):
    out=cache/(label+".npz")
    if out.exists(): return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=30
    bpy.ops.import_scene.gltf(filepath=str(glb))
    arm=next(o for o in scene.objects if o.type=="ARMATURE")
    obj=next(o for o in scene.objects if o.type=="MESH" and any(m.type=="ARMATURE" for m in o.modifiers))
    bones=[b.name for b in arm.pose.bones]
    act=arm.animation_data.action
    start,end=[int(round(v)) for v in act.frame_range]
    assert end-start==59,(label,start,end)
    dg=bpy.context.evaluated_depsgraph_get()
    obj.data.calc_loop_triangles()
    triangles=np.array([t.vertices[:] for t in obj.data.loop_triangles])
    colors=[]
    for mat in obj.data.materials:
        bs=next((n for n in mat.node_tree.nodes if n.type=="BSDF_PRINCIPLED"),None) if mat.use_nodes else None
        colors.append(list(bs.inputs['Base Color'].default_value[:3] if bs else mat.diffuse_color[:3]))
    face_colors=np.array(colors)[[t.material_index for t in obj.data.loop_triangles]]
    foot_names=["FrontFoot.L","FrontFoot.R","BackFoot.L","BackFoot.R"]
    foot_masks=[]
    for name in foot_names:
        group=obj.vertex_groups[name].index
        foot_masks.append([any(g.group==group and g.weight>0.5 for g in v.groups) for v in obj.data.vertices])
    vertices=[]; heads=[]
    for frame in range(start,end+1):
        scene.frame_set(frame)
        eo=obj.evaluated_get(dg)
        mesh=eo.to_mesh()
        vertices.append([list(eo.matrix_world @ v.co) for v in mesh.vertices])
        eo.to_mesh_clear()
        heads.append([list(arm.matrix_world @ arm.pose.bones[n].head) for n in bones])
    np.savez_compressed(out,vertices=np.array(vertices,dtype=np.float32),triangles=triangles,colors=face_colors,
        heads=np.array(heads),names=bones,foot_masks=foot_masks,feet=foot_names,frames=[start,end],glb=str(glb))
    print("EVALUATED",label,start,end)
for animal,action in [('Cow','walk_forward'),('Horse','walk_forward'),('Pig','turn_around'),('Sheep','jump_up')]:
    path=next((old/animal/action/"samples/animated").glob("*.glb"))
    extract(f"{animal}_{action}_old_42",animal,path)
for path in sorted((run/"outputs").glob("*/samples/animated/*.glb")):
    label=path.parents[2].name
    if (path.parents[2]/"export.log").exists() and "BATCH DONE" in (path.parents[2]/"export.log").read_text(errors="ignore"):
        extract(label,label.split("_")[0],path)