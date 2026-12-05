import csv
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

RUN = Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01')
tag = sys.argv[sys.argv.index('--') + 1]
job = json.loads((RUN / 'jobs' / f'{tag}.json').read_text(encoding='utf-8'))
out = RUN / 'roundtrip' / tag
out.mkdir(parents=True, exist_ok=True)
export_dir = Path(job['export_dir'])
paths = {
    'glb': sorted(export_dir.glob('*.glb')),
    'fbx': sorted(export_dir.glob('*.fbx')),
}
assert all(len(v) == 1 for v in paths.values()), paths
paths = {kind: values[0] for kind, values in paths.items()}
expected_frames = int(job['expected_frames'])
expected_fps = int(job['fps'])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(path, kind, collect_geometry):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = expected_fps
    scene.render.fps_base = 1.0
    if kind == 'glb':
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        bpy.ops.import_scene.fbx(filepath=str(path))
    arms = [obj for obj in scene.objects if obj.type == 'ARMATURE']
    meshes = [obj for obj in scene.objects if obj.type == 'MESH' and any(m.type == 'ARMATURE' for m in obj.modifiers)]
    assert len(arms) == 1, (kind, 'armatures', len(arms))
    assert meshes, (kind, 'no skinned meshes')
    arm = arms[0]
    assert arm.animation_data and arm.animation_data.action, (kind, 'no armature action')
    action = arm.animation_data.action
    start, end = [int(round(v)) for v in action.frame_range]
    frames = end - start + 1
    fps = scene.render.fps / scene.render.fps_base
    assert frames == expected_frames, (kind, 'frames', frames, expected_frames)
    assert abs(fps - expected_fps) < 1e-6, (kind, 'fps', fps)
    assert start in (0, 1), (kind, 'action start', start)
    root_name = 'root' if 'root' in arm.pose.bones else job['joint_names'][0]
    assert root_name in arm.pose.bones
    parts = []
    total_vertices = 0
    total_triangles = 0
    all_triangles = []
    all_colors = []
    all_rest = []
    foot_masks = [[] for _ in job['feet']]
    for obj in meshes:
        mesh = obj.data
        mesh.calc_loop_triangles()
        triangles = np.array([tri.vertices[:] for tri in mesh.loop_triangles], dtype=np.int32)
        rest = np.array([list(obj.matrix_world @ v.co) for v in mesh.vertices], dtype=np.float32)
        colors = []
        attribute = mesh.color_attributes.active_color
        for tri in mesh.loop_triangles:
            material = mesh.materials[tri.material_index]
            color = np.array(material.diffuse_color[:3] if material else [0.65, 0.70, 0.75], dtype=float)
            if attribute is not None:
                indices = tri.loops if attribute.domain == 'CORNER' else tri.vertices
                color *= np.mean([attribute.data[index].color[:3] for index in indices], axis=0)
            colors.append(color)
        masks = []
        for foot_index, name in enumerate(job['feet']):
            if name not in obj.vertex_groups:
                mask = np.zeros(len(mesh.vertices), dtype=bool)
            else:
                group = obj.vertex_groups[name].index
                mask = np.array([any(g.group == group and g.weight > 0.5 for g in v.groups) for v in mesh.vertices], dtype=bool)
            foot_masks[foot_index].append(mask)
            masks.append(mask)
        parts.append({'obj': obj, 'offset': total_vertices, 'n': len(mesh.vertices)})
        total_vertices += len(mesh.vertices)
        total_triangles += len(triangles)
        all_triangles.append(triangles + (total_vertices - len(mesh.vertices)))
        all_colors.extend(colors)
        all_rest.append(rest)
    combined_foot_masks = []
    for masks in foot_masks:
        combined = np.concatenate(masks) if masks else np.zeros(total_vertices, dtype=bool)
        assert combined.any(), (kind, 'empty foot vertex group')
        combined_foot_masks.append(combined)
    combined_foot_masks = np.array(combined_foot_masks)
    roots = []
    whole_min = []
    max_vertex_steps = []
    foot_min = []
    foot_mean = []
    foot_centers = []
    vertices_all = [] if collect_geometry else None
    previous = None
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        chunks = []
        for part in parts:
            obj = part['obj']
            evaluated = obj.evaluated_get(depsgraph)
            evaluated_mesh = evaluated.to_mesh()
            assert len(evaluated_mesh.vertices) == part['n']
            chunks.append(np.array([list(evaluated.matrix_world @ v.co) for v in evaluated_mesh.vertices], dtype=np.float32))
            evaluated.to_mesh_clear()
        vertices = np.concatenate(chunks)
        assert vertices.shape == (total_vertices, 3)
        assert np.isfinite(vertices).all(), (kind, 'nonfinite vertices', frame)
        root = np.array(arm.matrix_world @ arm.pose.bones[root_name].head, dtype=np.float32)
        assert np.isfinite(root).all()
        roots.append(root)
        whole_min.append(float(vertices[:, 2].min()))
        foot_min.append([float(vertices[mask, 2].min()) for mask in combined_foot_masks])
        foot_mean.append([float(vertices[mask, 2].mean()) for mask in combined_foot_masks])
        foot_centers.append([vertices[mask].mean(axis=0).tolist() for mask in combined_foot_masks])
        if previous is None:
            max_vertex_steps.append(0.0)
        else:
            max_vertex_steps.append(float(np.linalg.norm(vertices.astype(float) - previous.astype(float), axis=1).max()))
        previous = vertices
        if collect_geometry:
            vertices_all.append(vertices)
    roots = np.array(roots, dtype=np.float32)
    foot_min = np.array(foot_min, dtype=np.float32)
    foot_mean = np.array(foot_mean, dtype=np.float32)
    foot_centers = np.array(foot_centers, dtype=np.float32)
    root_steps = np.linalg.norm(np.diff(roots.astype(float), axis=0), axis=1)
    rest = np.concatenate(all_rest)
    rest_height = float(np.ptp(rest[:, 2]))
    contact_threshold = max(0.005, 0.02 * rest_height)
    contacts = foot_min <= contact_threshold
    foot_horizontal_speeds = np.zeros((frames, len(job['feet'])), dtype=np.float32)
    foot_horizontal_speeds[1:] = np.linalg.norm(np.diff(foot_centers[:, :, :2].astype(float), axis=0), axis=-1) * expected_fps
    contact_slide = np.where(contacts, foot_horizontal_speeds, np.nan)
    fcurves = list(action.fcurves)
    result = {
        'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size,
        'frames': frames, 'fps': fps, 'duration_seconds': frames / fps,
        'action_name': action.name, 'action_frame_range': [start, end],
        'clip_frame_origin': '0-based clip indices are frame - action_frame_range[0]',
        'action_fcurves': len(fcurves),
        'action_keyframe_points': int(sum(len(fc.keyframe_points) for fc in fcurves)),
        'armature_bones': len(arm.data.bones),
        'armature_bone_names': [bone.name for bone in arm.data.bones],
        'skinned_mesh_objects': len(meshes),
        'vertices_per_frame': total_vertices, 'triangles': total_triangles,
        'all_evaluated_vertices_finite': True,
        'rest_height_blender_z': rest_height,
        'contact_threshold_z': contact_threshold,
        'max_adjacent_root_displacement': float(root_steps.max()),
        'max_adjacent_root_displacement_to_frame': int(root_steps.argmax() + 1),
        'max_adjacent_vertex_displacement': float(max(max_vertex_steps)),
        'max_adjacent_vertex_displacement_to_frame': int(np.argmax(max_vertex_steps)),
        'max_ground_penetration': float(max(0.0, -min(whole_min))),
        'max_ground_penetration_frame': int(np.argmin(whole_min)),
        'root_positions': roots.tolist(),
        'foot_min_z': foot_min.tolist(),
        'foot_mean_z': foot_mean.tolist(),
        'contact_frame_counts': contacts.sum(axis=0).astype(int).tolist(),
        'contact_horizontal_speed_median_per_foot': [float(np.nanmedian(contact_slide[:, j])) if np.isfinite(contact_slide[:, j]).any() else None for j in range(len(job['feet']))],
        'contact_horizontal_speed_p95_per_foot': [float(np.nanpercentile(contact_slide[:, j], 95)) if np.isfinite(contact_slide[:, j]).any() else None for j in range(len(job['feet']))],
        'max_contact_horizontal_speed_per_foot': [float(np.nanmax(contact_slide[:, j])) if np.isfinite(contact_slide[:, j]).any() else None for j in range(len(job['feet']))],
    }
    if collect_geometry:
        vertices_all = np.array(vertices_all, dtype=np.float32)
        triangles = np.concatenate(all_triangles)
        a, b = np.unique(np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0).T
        rest_lengths = np.linalg.norm(rest[a].astype(float) - rest[b].astype(float), axis=1)
        valid = rest_lengths > 1e-5
        a, b, rest_lengths = a[valid], b[valid], rest_lengths[valid]
        lengths = np.linalg.norm(vertices_all[:, a].astype(float) - vertices_all[:, b].astype(float), axis=-1)
        ratios = lengths / rest_lengths
        result['worst_frame_p99_edge_stretch'] = float(np.percentile(ratios, 99, axis=1).max())
        result['max_edge_stretch'] = float(ratios.max())
        np.savez_compressed(
            out / 'geometry.npz', vertices=vertices_all, triangles=triangles,
            colors=np.array(all_colors, dtype=np.float32), roots=roots,
            foot_masks=combined_foot_masks, foot_min_z=foot_min, foot_mean_z=foot_mean,
            foot_centers=foot_centers, contacts=contacts,
            foot_horizontal_speeds=foot_horizontal_speeds,
            feet=np.array(job['feet']), rest=rest,
            glb=str(path), glb_sha256=sha256(path), ground_z=0.0,
            rest_height=rest_height, contact_threshold=contact_threshold,
        )
        rows = []
        for frame in range(frames):
            row = {
                'frame': frame,
                'root_x': float(roots[frame, 0]), 'root_y': float(roots[frame, 1]), 'root_z_blender': float(roots[frame, 2]),
                'root_step_to_frame': 0.0 if frame == 0 else float(root_steps[frame - 1]),
                'max_vertex_step_to_frame': float(max_vertex_steps[frame]),
                'whole_mesh_min_z': float(whole_min[frame]),
            }
            for j, foot in enumerate(job['feet']):
                row[f'{foot}_min_z'] = float(foot_min[frame, j])
                row[f'{foot}_contact'] = bool(contacts[frame, j])
                row[f'{foot}_horizontal_speed'] = float(foot_horizontal_speeds[frame, j])
                row[f'{foot}_contact_slide_speed'] = None if not contacts[frame, j] else float(foot_horizontal_speeds[frame, j])
            rows.append(row)
        with (out / 'per_frame_skin.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        np.save(out / 'fbx_roots.npy', roots)
    print('ROUNDTRIP', tag, kind, 'frames', frames, 'fps', fps, 'verts', total_vertices, 'bones', len(arm.data.bones), flush=True)
    return result, roots


summaries = {'tag': tag, 'job': str(RUN / 'jobs' / f'{tag}.json'), 'formats': {}}
roots_by_format = {}
for kind in ('glb', 'fbx'):
    result, roots = inspect(paths[kind], kind, kind == 'glb')
    summaries['formats'][kind] = result
    roots_by_format[kind] = roots
root_difference = np.linalg.norm(roots_by_format['glb'].astype(float) - roots_by_format['fbx'].astype(float), axis=1)
summaries['glb_fbx_root_position_difference'] = {
    'max': float(root_difference.max()), 'mean': float(root_difference.mean()),
    'max_frame': int(root_difference.argmax()),
}
summaries['technical_roundtrip_pass'] = True
(out / 'summary.json').write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding='utf-8')
print('ROUNDTRIP_COMPLETED', tag, 'root_max_diff_glb_fbx', float(root_difference.max()), flush=True)
