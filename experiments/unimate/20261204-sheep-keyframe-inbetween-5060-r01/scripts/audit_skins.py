import hashlib
import json
import struct
from pathlib import Path

import bpy
import numpy as np

RUN = Path(__file__).resolve().parents[1]
GEOMETRY = RUN / 'exports/geometry'
GEOMETRY.mkdir(parents=True, exist_ok=True)
FEET = ['FrontFoot.L', 'FrontFoot.R', 'BackFoot.L', 'BackFoot.R']
REST_HEIGHT = 1.124968933
FPS = 30


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intervals(mask):
    result = []
    start = None
    for index, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            result.append([start, index - 1])
            start = None
    return result


jobs = [f'{case}_{variant}' for case in ('jump', 'bow') for variant in ('reference', 'linear', 'aligned_42', 'aligned_43')]
summaries = {}
for tag in jobs:
    glb = RUN / f'exports/glb/{tag}/Sheep-{tag}-rep_0-0.glb'
    assert glb.is_file(), glb
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=str(glb))
    arms = [obj for obj in scene.objects if obj.type == 'ARMATURE']
    meshes = [obj for obj in scene.objects if obj.type == 'MESH' and any(m.type == 'ARMATURE' for m in obj.modifiers)]
    assert len(arms) == 1 and len(meshes) == 1
    arm, obj = arms[0], meshes[0]
    start, end = [int(round(v)) for v in arm.animation_data.action.frame_range]
    assert end - start + 1 == 60
    mesh = obj.data
    mesh.calc_loop_triangles()
    triangles = np.array([tri.vertices[:] for tri in mesh.loop_triangles], dtype=np.int32)
    raw = glb.read_bytes()
    document = json.loads(raw[20:20 + struct.unpack_from('<I', raw, 12)[0]])
    materials = {
        material['name']: np.array(material.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])[:3])
        for material in document['materials']
    }
    attribute = mesh.color_attributes.active_color
    colors = []
    for tri in mesh.loop_triangles:
        color = materials[mesh.materials[tri.material_index].name].copy()
        if attribute is not None:
            indices = tri.loops if attribute.domain == 'CORNER' else tri.vertices
            color *= np.mean([attribute.data[index].color[:3] for index in indices], axis=0)
        colors.append(color)
    foot_masks = []
    for name in FEET:
        group = obj.vertex_groups[name].index
        foot_masks.append([any(g.group == group and g.weight > 0.5 for g in vertex.groups) for vertex in mesh.vertices])
    foot_masks = np.array(foot_masks, dtype=bool)
    rest = np.array([list(obj.matrix_world @ vertex.co) for vertex in mesh.vertices], dtype=np.float32)
    edges = np.unique(np.sort(np.vstack([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]],
    ]), axis=1), axis=0)
    rest_lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    valid = rest_lengths > 1e-4
    valid_edges = edges[valid]
    valid_lengths = rest_lengths[valid]
    vertices = []
    roots = []
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        evaluated_mesh = evaluated.to_mesh()
        assert len(evaluated_mesh.vertices) == len(mesh.vertices)
        vertices.append([list(evaluated.matrix_world @ vertex.co) for vertex in evaluated_mesh.vertices])
        evaluated.to_mesh_clear()
        roots.append(list(arm.matrix_world @ arm.pose.bones['root'].head))
    vertices = np.array(vertices, dtype=np.float32)
    roots = np.array(roots, dtype=np.float32)
    a, b = valid_edges.T
    strain = np.linalg.norm(vertices[:, a].astype(float) - vertices[:, b].astype(float), axis=-1) / valid_lengths
    steps = np.linalg.norm(np.diff(vertices.astype(float), axis=0), axis=-1)
    whole_min = vertices[:, :, 2].min(axis=1)
    foot_min = np.stack([vertices[:, mask, 2].min(axis=1) for mask in foot_masks], axis=1)
    airborne = foot_min > 0.05 * REST_HEIGHT
    all_airborne = airborne.all(axis=1)
    digest = sha256(glb)
    np.savez_compressed(
        GEOMETRY / f'{tag}.npz',
        vertices=vertices,
        triangles=triangles,
        colors=np.array(colors),
        roots=roots,
        foot_masks=foot_masks,
        feet=FEET,
        glb=str(glb),
        glb_sha256=digest,
        ground_z=0.0,
        rest_height=REST_HEIGHT,
    )
    summaries[tag] = {
        'glb': str(glb),
        'glb_sha256': digest,
        'frames': 60,
        'fps': FPS,
        'vertices_per_frame': int(vertices.shape[1]),
        'whole_mesh_initial_min_z': float(whole_min[0]),
        'whole_mesh_final_min_z': float(whole_min[-1]),
        'max_ground_penetration': float(max(0.0, -whole_min.min())),
        'max_ground_penetration_frame': int(whole_min.argmin()),
        'max_adjacent_vertex_displacement': float(steps.max()),
        'max_adjacent_vertex_displacement_to_frame': int(steps.max(axis=1).argmax() + 1),
        'worst_frame_p99_edge_stretch': float(np.percentile(strain, 99, axis=1).max()),
        'max_edge_stretch': float(strain.max()),
        'all_four_skin_airborne_frames': int(all_airborne.sum()),
        'all_four_skin_airborne_intervals': intervals(all_airborne),
        'last3_whole_mesh_min_z': whole_min[-3:].tolist(),
        'root_height_range': float(np.ptp(roots[:, 2])),
        'ground_penetration_note': 'Recorded descriptively; light penetration is not a pass/fail veto in this experiment.',
    }
    print('AUDITED', tag, summaries[tag]['max_ground_penetration'], flush=True)
(RUN / 'exports/skin_metrics.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
print('SKIN_AUDIT_COMPLETED', len(summaries))
