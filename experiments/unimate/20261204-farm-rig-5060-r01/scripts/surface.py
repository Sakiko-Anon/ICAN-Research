"""Compare animated mesh edge lengths to the unposed mesh on reimport; recover glTF material colors."""
import bpy,json,struct,re
from pathlib import Path
import numpy as np
run=Path(__file__).resolve().parents[1]
folder=run/'outputs/surfaces'
folder.mkdir(exist_ok=True)
for path in sorted((run/'outputs/geometry').glob('*.npz')):
    target=folder/(path.stem+'.npz')
    if target.is_file(): continue
    c=np.load(path); glb=Path(str(c['glb']))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps=30
    bpy.ops.import_scene.gltf(filepath=str(glb))
    mesh=next(o for o in bpy.context.scene.objects if o.type=="MESH" and any(m.type=="ARMATURE" for m in o.modifiers))
    raw=glb.read_bytes()
    doc=json.loads(raw[20:20+struct.unpack_from('<I',raw,12)[0]])
    mats={m['name']:np.array(m.get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1])[:3]) for m in doc['materials']}
    me=mesh.data
    me.calc_loop_triangles()
    faces=np.array([tri.vertices[:] for tri in me.loop_triangles])
    assert np.array_equal(faces,c['triangles'])
    attr=me.color_attributes.active_color
    colors=[]
    for tri in me.loop_triangles:
        mat=me.materials[tri.material_index]
        color=mats[mat.name].copy()
        if attr is not None:
            inds=tri.loops if attr.domain=='CORNER' else tri.vertices
            color*=np.mean([attr.data[j].color[:3] for j in inds],axis=0)
        colors.append(color)
    vertices=c['vertices']
    rest=np.array([list(mesh.matrix_world@v.co) for v in me.vertices])
    edges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    length=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    valid=length>1e-4
    a,b=edges[valid].T
    strain=np.linalg.norm(vertices[:,a]-vertices[:,b],axis=-1)/length[valid]
    np.savez_compressed(target,colors=np.array(colors),p99_stretch=np.percentile(strain,99,axis=1),max_stretch=strain.max(1),fraction_over_15=(strain>1.5).mean(axis=1))
    print(path.stem,'p99/max',np.percentile(strain,99,axis=1).max(),strain.max())