import csv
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
AIRBORNE_THRESHOLD = 0.05 * REST_HEIGHT
LANDING_THRESHOLD = 0.10 * REST_HEIGHT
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


def window_max(values, start, end):
    if start is None:
        return {'value': None, 'to_frame': None}
    lo, hi = max(0, start - 2), min(59, end + 3)
    part = values[lo:hi]
    return {'value': float(part.max()), 'to_frame': int(part.argmax() + lo + 1)}


jobs = json.loads((RUN / 'exports/jobs.json').read_text())
summaries = {}
rows = []
for job in jobs:
    tag = job['tag']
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
    assert all(mask.any() for mask in foot_masks)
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
    strain_p99 = np.percentile(strain, 99, axis=1)
    vertex_steps = np.linalg.norm(np.diff(vertices.astype(float), axis=0), axis=-1)
    max_vertex_steps = vertex_steps.max(axis=1)
    root_steps = np.linalg.norm(np.diff(roots.astype(float), axis=0), axis=-1)
    root_z_steps = np.abs(np.diff(roots[:, 2].astype(float)))
    whole_min = vertices[:, :, 2].min(axis=1)
    foot_min = np.stack([vertices[:, mask, 2].min(axis=1) for mask in foot_masks], axis=1)
    foot_mean = np.stack([vertices[:, mask, 2].mean(axis=1) for mask in foot_masks], axis=1)
    all_airborne = (foot_min > AIRBORNE_THRESHOLD).all(axis=1)
    all_intervals = intervals(all_airborne)
    valid_intervals = [pair for pair in all_intervals if pair[0] > 0 and pair[1] < 59]
    main = max(valid_intervals, key=lambda pair: pair[1] - pair[0] + 1) if valid_intervals else None
    root_z = roots[:, 2]
    peak = int(root_z.argmax())
    peak_prominence = float(root_z[peak] - root_z[[0, -1]].mean())
    post_rebound = [] if main is None else [pair for pair in all_intervals if pair[0] > main[1]]
    last3_contact = bool((foot_min[-3:] <= LANDING_THRESHOLD).all())
    terminal_root_close = bool(abs(root_z[-1] - root_z[0]) <= LANDING_THRESHOLD)
    flight_ok = main is not None and main[1] - main[0] + 1 >= 6
    peak_ok = 5 <= peak <= 54 and peak_prominence >= AIRBORNE_THRESHOLD
    numeric_pass = bool(flight_ok and peak_ok and last3_contact and terminal_root_close and not post_rebound)
    digest = sha256(glb)
    np.savez_compressed(
        GEOMETRY / f'{tag}.npz',
        vertices=vertices,
        triangles=triangles,
        colors=np.array(colors),
        roots=roots,
        foot_masks=foot_masks,
        foot_min_z=foot_min,
        foot_mean_z=foot_mean,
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
        'root_peak_z_blender': float(root_z[peak]),
        'root_peak_frame': peak,
        'root_peak_above_endpoint_mean': peak_prominence,
        'root_height_range_descriptive_only': float(np.ptp(root_z)),
        'root_z_all_frames': root_z.tolist(),
        'max_adjacent_root_displacement': float(root_steps.max()),
        'max_adjacent_root_displacement_to_frame': int(root_steps.argmax() + 1),
        'max_adjacent_root_height_change': float(root_z_steps.max()),
        'max_adjacent_root_height_change_to_frame': int(root_z_steps.argmax() + 1),
        'max_adjacent_vertex_displacement': float(max_vertex_steps.max()),
        'max_adjacent_vertex_displacement_to_frame': int(max_vertex_steps.argmax() + 1),
        'takeoff_root_step': window_max(root_steps, main[0] if main else None, main[0] if main else None),
        'takeoff_vertex_step': window_max(max_vertex_steps, main[0] if main else None, main[0] if main else None),
        'landing_root_step': window_max(root_steps, main[1] if main else None, main[1] if main else None),
        'landing_vertex_step': window_max(max_vertex_steps, main[1] if main else None, main[1] if main else None),
        'all_four_skin_airborne_intervals': all_intervals,
        'main_valid_airborne_interval': main,
        'main_airborne_frames': 0 if main is None else main[1] - main[0] + 1,
        'main_airborne_seconds': 0.0 if main is None else (main[1] - main[0] + 1) / FPS,
        'initial_frame_airborne': bool(all_airborne[0]),
        'post_main_airborne_rebound_intervals': post_rebound,
        'last3_foot_min_z': foot_min[-3:].tolist(),
        'last3_foot_mean_z': foot_mean[-3:].tolist(),
        'last3_whole_mesh_min_z': whole_min[-3:].tolist(),
        'last5_root_z': root_z[-5:].tolist(),
        'last5_max_adjacent_root_height_change': float(root_z_steps[-4:].max()),
        'last5_max_adjacent_root_displacement': float(root_steps[-4:].max()),
        'focus_27_29': {
            'frames': [27, 28, 29],
            'root_z': root_z[27:30].tolist(),
            'root_displacement_to_frame': root_steps[26:29].tolist(),
            'root_height_change_to_frame': root_z_steps[26:29].tolist(),
            'foot_min_z': foot_min[27:30].tolist(),
            'all_four_feet_airborne': all_airborne[27:30].tolist(),
        },
        'terminal_root_height_change_58_to_59': float(root_z[59] - root_z[58]),
        'terminal_root_displacement_58_to_59': float(root_steps[58]),
        'terminal_root_height_abs_difference': float(abs(root_z[-1] - root_z[0])),
        'last3_all_feet_within_landing_threshold': last3_contact,
        'max_ground_penetration': float(max(0.0, -whole_min.min())),
        'max_ground_penetration_frame': int(whole_min.argmin()),
        'worst_frame_p99_edge_stretch': float(strain_p99.max()),
        'worst_frame_p99_edge_stretch_frame': int(strain_p99.argmax()),
        'max_edge_stretch': float(strain.max()),
        'max_edge_stretch_frame': int(strain.max(axis=1).argmax()),
        'criteria': {
            'valid_flight_at_least_6_frames': bool(flight_ok),
            'interior_root_peak_at_least_005H': bool(peak_ok),
            'last3_landing': last3_contact,
            'terminal_root_close': terminal_root_close,
            'no_post_main_airborne_rebound': not post_rebound,
            'numeric_identifiable_jump': numeric_pass,
            'adjacent_root_discontinuity_flag': bool(root_steps.max() > 0.10 * REST_HEIGHT),
            'adjacent_vertex_discontinuity_flag': bool(max_vertex_steps.max() > 0.15 * REST_HEIGHT),
            'skin_deformation_flag': bool(strain_p99.max() > 1.50 or strain.max() > 2.0),
            'visual_naturalness_requires_separate_review': True,
        },
        'ground_penetration_note': 'Recorded descriptively; light penetration alone is not a veto.',
    }
    for frame in range(60):
        row = {
            'tag': tag, 'frame': frame,
            'root_x_blender': float(roots[frame, 0]),
            'root_y_blender': float(roots[frame, 1]),
            'root_z_blender': float(root_z[frame]),
            'all_four_feet_airborne': bool(all_airborne[frame]),
            'whole_mesh_min_z': float(whole_min[frame]),
            'p99_edge_stretch': float(strain_p99[frame]),
            'max_adjacent_root_displacement_to_this_frame': 0.0 if frame == 0 else float(root_steps[frame - 1]),
            'max_adjacent_vertex_displacement_to_this_frame': 0.0 if frame == 0 else float(max_vertex_steps[frame - 1]),
        }
        for index, foot in enumerate(FEET):
            row[f'{foot}_min_z'] = float(foot_min[frame, index])
            row[f'{foot}_mean_z'] = float(foot_mean[frame, index])
        rows.append(row)
    print('AUDITED', tag, 'peak', peak, float(root_z[peak]), 'flight', main,
          'numeric', numeric_pass, flush=True)
(RUN / 'exports/skin_metrics.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
with (RUN / 'per_frame_skin.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('SKIN_AUDIT_COMPLETED', len(summaries))
