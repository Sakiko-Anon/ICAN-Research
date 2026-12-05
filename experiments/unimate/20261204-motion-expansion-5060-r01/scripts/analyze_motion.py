import csv
import json
import sys
from pathlib import Path

import numpy as np
from Quaternions import Quaternions

from unimate.utils.motion_utils import recover_unimate_joint_pos_from_rot, recover_unimate_root_quat_and_pos

RUN = Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01')
tag = sys.argv[1]
job = json.loads((RUN / 'jobs' / f'{tag}.json').read_text(encoding='utf-8'))
out = RUN / 'analysis' / tag
out.mkdir(parents=True, exist_ok=True)
motion = np.load(job['motion'])
cond = np.load(job['cond_path'], allow_pickle=True).item()[job['asset_name']]
parents = np.asarray(cond['parents'], dtype=int)
offsets = np.asarray(cond['tpos_offsets'], dtype=float)
positions = np.asarray(recover_unimate_joint_pos_from_rot(motion, parents, offsets), dtype=float)
roots = positions[:, 0]
facing, integrated_roots = recover_unimate_root_quat_and_pos(motion[:, 0, :])
assert np.max(np.abs(roots - integrated_roots)) < 2e-5
T = len(motion)
fps = int(job['fps'])
heading = -facing * np.tile(np.array([0.0, 0.0, 1.0]), (T, 1))
yaw = np.degrees(np.unwrap(np.arctan2(heading[:, 0], heading[:, 2])))
yaw_step = np.zeros(T)
yaw_step[1:] = np.diff(yaw)
root_delta = np.zeros_like(roots)
root_delta[1:] = np.diff(roots, axis=0)
root_speed = np.linalg.norm(root_delta, axis=1) * fps
root_horizontal_speed = np.linalg.norm(root_delta[:, [0, 2]], axis=1) * fps
limb_delta = np.zeros_like(positions)
limb_delta[1:] = np.diff(positions, axis=0)
limb_speeds = np.linalg.norm(limb_delta, axis=-1) * fps
limb_mean_speed = limb_speeds.mean(axis=1)
limb_max_speed = limb_speeds.max(axis=1)
limb_max_joint = np.array(job['joint_names'], dtype=object)[limb_speeds.argmax(axis=1)]
nonroot_speeds = limb_speeds[:, 1:]
nonroot_mean_speed = nonroot_speeds.mean(axis=1)
nonroot_max_speed = nonroot_speeds.max(axis=1)
nonroot_max_joint = np.array(job['joint_names'][1:], dtype=object)[nonroot_speeds.argmax(axis=1)]
foot_indices = [job['joint_names'].index(name) for name in job['feet']]
foot_speeds = limb_speeds[:, foot_indices]
foot_heights = positions[:, foot_indices, 1]
rest_height = float(np.ptp(offsets[:, 1]))

skin_path = RUN / 'roundtrip' / tag / 'geometry.npz'
with np.load(skin_path) as skin:
    contacts = skin['contacts'].astype(bool)
    skin_foot_speeds = skin['foot_horizontal_speeds'].astype(float)
    skin_roots = skin['roots'].astype(float)
    foot_min_z = skin['foot_min_z'].astype(float)
    contact_threshold = float(skin['contact_threshold'])
contact_slide = np.where(contacts, skin_foot_speeds, np.nan)
contact_slide_max = np.zeros(T, dtype=float)
contact_slide_mean = np.zeros(T, dtype=float)
for t in range(T):
    values = skin_foot_speeds[t, contacts[t]]
    if len(values):
        contact_slide_max[t] = values.max()
        contact_slide_mean[t] = values.mean()
contact_count = contacts.sum(axis=1)

rows = []
for t in range(T):
    row = {
        'frame': t, 'segment_index': int(np.searchsorted(job['segment_starts'], t, side='right') - 1),
        'root_x': roots[t, 0], 'root_y': roots[t, 1], 'root_z': roots[t, 2],
        'heading_x': heading[t, 0], 'heading_z': heading[t, 2], 'yaw_deg_unwrapped': yaw[t],
        'yaw_step_deg_to_frame': yaw_step[t], 'root_speed_to_frame': root_speed[t],
        'root_horizontal_speed_to_frame': root_horizontal_speed[t],
        'limb_mean_speed_to_frame': limb_mean_speed[t], 'limb_max_speed_to_frame': limb_max_speed[t],
        'limb_max_joint': str(limb_max_joint[t]),
        'nonroot_mean_speed_to_frame': nonroot_mean_speed[t],
        'nonroot_max_speed_to_frame': nonroot_max_speed[t],
        'nonroot_max_joint': str(nonroot_max_joint[t]),
        'skin_contact_count': int(contact_count[t]),
        'skin_contact_slide_max': contact_slide_max[t], 'skin_contact_slide_mean': contact_slide_mean[t],
    }
    for j, name in enumerate(job['feet']):
        row[f'{name}_npy_y'] = foot_heights[t, j]
        row[f'{name}_npy_speed'] = foot_speeds[t, j]
        row[f'{name}_skin_min_z'] = foot_min_z[t, j]
        row[f'{name}_skin_contact'] = bool(contacts[t, j])
        row[f'{name}_skin_horizontal_speed'] = skin_foot_speeds[t, j]
    rows.append(row)
with (out / 'per_frame.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

segment_starts = job['segment_starts']
segment_ends = segment_starts[1:] + [T]
nominal_frames = []
for start, end in zip(segment_starts, segment_ends):
    nominal_frames.extend(range(start + 5, end - 4))
nominal_frames = np.array([
    t for t in nominal_frames if 1 <= t < T
    and all(abs(t - seam) > 5 for seam in job['first_new_frames'])
], dtype=int)


def stats(values, indices):
    data = np.asarray(values, dtype=float)[indices]
    data = data[np.isfinite(data)]
    if not len(data):
        return {'median': None, 'p95': None, 'max': None, 'mean': None}
    return {k: float(v) for k, v in {
        'median': np.median(data), 'p95': np.percentile(data, 95),
        'max': data.max(), 'mean': data.mean(),
    }.items()}


nominal = {
    'destination_frames': nominal_frames.tolist(),
    'definition': 'Within-segment destination frames, excluding five frames at every segment boundary; appended segments therefore retain only their actually concatenated interior.',
    'root_horizontal_speed': stats(root_horizontal_speed, nominal_frames),
    'root_speed': stats(root_speed, nominal_frames),
    'yaw_abs_step_deg': stats(np.abs(yaw_step), nominal_frames),
    'limb_mean_speed': stats(limb_mean_speed, nominal_frames),
    'limb_max_speed': stats(limb_max_speed, nominal_frames),
    'nonroot_mean_speed': stats(nonroot_mean_speed, nominal_frames),
    'nonroot_max_speed': stats(nonroot_max_speed, nominal_frames),
    'contact_slide_max': stats(contact_slide_max, nominal_frames),
}

segments = []
for index, (start, end, prompt) in enumerate(zip(segment_starts, segment_ends, job['prompts'])):
    delta = roots[end - 1] - roots[start]
    segments.append({
        'segment_index': index, 'prompt': prompt, 'start': start, 'end_exclusive': end,
        'frames': end - start, 'root_start': roots[start].tolist(), 'root_end': roots[end - 1].tolist(),
        'root_net_displacement': delta.tolist(),
        'root_net_horizontal_distance': float(np.linalg.norm(delta[[0, 2]])),
        'root_horizontal_path_length': float(np.linalg.norm(root_delta[start + 1:end, [0, 2]], axis=1).sum()),
        'yaw_start_deg': float(yaw[start]), 'yaw_end_deg': float(yaw[end - 1]),
        'yaw_change_deg': float(yaw[end - 1] - yaw[start]),
        'yaw_range_deg': [float(yaw[start:end].min()), float(yaw[start:end].max())],
        'root_horizontal_speed_mean': float(root_horizontal_speed[start + 1:end].mean()),
        'root_horizontal_speed_p95': float(np.percentile(root_horizontal_speed[start + 1:end], 95)),
        'limb_mean_speed_mean': float(limb_mean_speed[start + 1:end].mean()),
        'nonroot_mean_speed_mean': float(nonroot_mean_speed[start + 1:end].mean()),
        'nonroot_max_speed_p95': float(np.percentile(nonroot_max_speed[start + 1:end], 95)),
        'contact_slide_max_median': stats(contact_slide_max, np.arange(start + 1, end))['median'],
    })

seams = []
seam_rows = []
for seam in job['first_new_frames']:
    lo, hi = max(0, seam - 5), min(T - 1, seam + 5)
    indices = np.arange(lo, hi + 1)
    transition_indices = indices[indices > 0]
    for t in indices:
        seam_rows.append({
            'seam_first_new_frame': seam, 'frame': int(t), 'relative_to_seam': int(t - seam),
            'root_x': roots[t, 0], 'root_y': roots[t, 1], 'root_z': roots[t, 2],
            'yaw_deg_unwrapped': yaw[t], 'yaw_step_deg_to_frame': yaw_step[t],
            'root_horizontal_speed_to_frame': root_horizontal_speed[t],
            'root_speed_to_frame': root_speed[t], 'limb_mean_speed_to_frame': limb_mean_speed[t],
            'limb_max_speed_to_frame': limb_max_speed[t], 'limb_max_joint': str(limb_max_joint[t]),
            'nonroot_mean_speed_to_frame': nonroot_mean_speed[t],
            'nonroot_max_speed_to_frame': nonroot_max_speed[t],
            'nonroot_max_joint': str(nonroot_max_joint[t]),
            'skin_contact_slide_max': contact_slide_max[t], 'skin_contact_count': int(contact_count[t]),
        })
    root_nominal_p95 = nominal['root_horizontal_speed']['p95'] or 0.0
    limb_nominal_p95 = nominal['nonroot_max_speed']['p95'] or 0.0
    slide_nominal_p95 = nominal['contact_slide_max']['p95'] or 0.0
    root_step = float(root_horizontal_speed[seam] / fps)
    limb_step = float(nonroot_max_speed[seam] / fps)
    seams.append({
        'first_new_frame': seam, 'window_inclusive': [lo, hi],
        'previous_frame': seam - 1, 'new_segment_local_frame': job['overlap'],
        'root_at_previous': roots[seam - 1].tolist(), 'root_at_first_new': roots[seam].tolist(),
        'root_displacement_across_seam': root_delta[seam].tolist(),
        'root_horizontal_displacement_across_seam': root_step,
        'root_horizontal_speed_across_seam': float(root_horizontal_speed[seam]),
        'root_horizontal_speed_to_previous': float(root_horizontal_speed[seam - 1]),
        'root_horizontal_speed_to_next': float(root_horizontal_speed[seam + 1]),
        'yaw_at_previous': float(yaw[seam - 1]), 'yaw_at_first_new': float(yaw[seam]),
        'yaw_step_across_seam_deg': float(yaw_step[seam]),
        'limb_mean_speed_across_seam': float(limb_mean_speed[seam]),
        'limb_max_speed_across_seam': float(limb_max_speed[seam]),
        'limb_max_joint_across_seam': str(limb_max_joint[seam]),
        'nonroot_mean_speed_across_seam': float(nonroot_mean_speed[seam]),
        'nonroot_max_speed_across_seam': float(nonroot_max_speed[seam]),
        'nonroot_max_joint_across_seam': str(nonroot_max_joint[seam]),
        'nonroot_max_displacement_across_seam': limb_step,
        'contact_slide_max_across_seam': float(contact_slide_max[seam]),
        'window_root_horizontal_speed_max': float(root_horizontal_speed[transition_indices].max()),
        'window_root_horizontal_speed_mean': float(root_horizontal_speed[transition_indices].mean()),
        'window_limb_max_speed_max': float(limb_max_speed[transition_indices].max()),
        'window_nonroot_max_speed_max': float(nonroot_max_speed[transition_indices].max()),
        'window_abs_yaw_step_max_deg': float(np.abs(yaw_step[transition_indices]).max()),
        'window_contact_slide_max': float(np.nanmax(contact_slide_max[transition_indices])),
        'nominal_root_horizontal_speed_p95': root_nominal_p95,
        'seam_root_speed_over_nominal_p95': float(root_horizontal_speed[seam] / max(root_nominal_p95, 1e-8)),
        'nominal_nonroot_max_speed_p95': limb_nominal_p95,
        'seam_nonroot_speed_over_nominal_p95': float(nonroot_max_speed[seam] / max(limb_nominal_p95, 1e-8)),
        'nominal_contact_slide_p95': slide_nominal_p95,
        'large_instantaneous_root_displacement_flag': bool(root_step > max(0.15 * rest_height, 3.0 * root_nominal_p95 / fps)),
        'large_instantaneous_limb_displacement_flag': bool(limb_step > max(0.30 * rest_height, 3.0 * limb_nominal_p95 / fps)),
        'large_yaw_step_flag': bool(abs(yaw_step[seam]) > 45.0),
        'contact_slide_above_3x_nominal_p95_flag': bool(contact_slide_max[seam] > max(0.5, 3.0 * slide_nominal_p95)),
    })
with (out / 'seam_windows.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(seam_rows[0]))
    writer.writeheader()
    writer.writerows(seam_rows)

semantic = None
if job['case'] == 'C' and job['overlap'] == 10:
    turn_start, turn_end = 60, 110
    walk_start, walk_end = 110, 160
    stand_start, stand_end = 160, 210
    heading_after = np.array([np.sin(np.radians(yaw[turn_end - 1])), np.cos(np.radians(yaw[turn_end - 1]))])
    walk_net = roots[walk_end - 1, [0, 2]] - roots[walk_start, [0, 2]]
    walk_steps = root_delta[walk_start + 1:walk_end, [0, 2]]
    semantic = {
        'turn_segment_60_109': {
            'yaw_change_deg_positive_is_left': float(yaw[turn_end - 1] - yaw[turn_start]),
            'yaw_min_max_deg': [float(yaw[turn_start:turn_end].min()), float(yaw[turn_start:turn_end].max())],
            'root_net_horizontal_distance': float(np.linalg.norm(roots[turn_end - 1, [0, 2]] - roots[turn_start, [0, 2]])),
            'root_horizontal_path_length': float(np.linalg.norm(root_delta[turn_start + 1:turn_end, [0, 2]], axis=1).sum()),
            'root_horizontal_speed_mean': float(root_horizontal_speed[turn_start + 1:turn_end].mean()),
            'limb_mean_speed_mean': float(limb_mean_speed[turn_start + 1:turn_end].mean()),
            'nonroot_mean_speed_mean': float(nonroot_mean_speed[turn_start + 1:turn_end].mean()),
        },
        'new_heading_walk_110_159': {
            'heading_at_109_xz': heading_after.tolist(),
            'root_net_xz': walk_net.tolist(),
            'net_projection_on_new_heading': float(walk_net @ heading_after),
            'step_projection_on_new_heading_sum': float((walk_steps @ heading_after).sum()),
            'forward_step_fraction': float(((walk_steps @ heading_after) > 0).mean()),
            'root_horizontal_path_length': float(np.linalg.norm(walk_steps, axis=1).sum()),
        },
        'stand_segment_160_209': {
            'root_net_horizontal_distance': float(np.linalg.norm(roots[stand_end - 1, [0, 2]] - roots[stand_start, [0, 2]])),
            'root_horizontal_path_length': float(np.linalg.norm(root_delta[stand_start + 1:stand_end, [0, 2]], axis=1).sum()),
            'root_horizontal_speed_mean': float(root_horizontal_speed[stand_start + 1:stand_end].mean()),
            'root_horizontal_speed_p95': float(np.percentile(root_horizontal_speed[stand_start + 1:stand_end], 95)),
            'root_horizontal_speed_max': float(root_horizontal_speed[stand_start + 1:stand_end].max()),
            'limb_mean_speed_mean': float(limb_mean_speed[stand_start + 1:stand_end].mean()),
            'limb_mean_speed_p95': float(np.percentile(limb_mean_speed[stand_start + 1:stand_end], 95)),
            'nonroot_mean_speed_mean': float(nonroot_mean_speed[stand_start + 1:stand_end].mean()),
            'nonroot_mean_speed_p95': float(np.percentile(nonroot_mean_speed[stand_start + 1:stand_end], 95)),
            'yaw_change_deg': float(yaw[stand_end - 1] - yaw[stand_start]),
        },
        'note': 'Measurements are descriptive; visual action identity and naturalness are reviewed separately from seam continuity.',
    }

result = {
    'tag': tag, 'motion': job['motion'], 'motion_sha256': job['motion_sha256'],
    'shape': list(motion.shape), 'frames': T, 'fps': fps, 'duration_seconds': T / fps,
    'overlap': job['overlap'], 'segment_starts': segment_starts, 'first_new_frames': job['first_new_frames'],
    'prompts': job['prompts'], 'joint_names': job['joint_names'], 'feet': job['feet'],
    'rest_height_npy_y': rest_height, 'skin_contact_threshold_z': contact_threshold,
    'coordinate_note': 'NPY is Y-up; yaw=atan2(heading.x,heading.z), unwrapped, positive from +Z toward +X (left). Skin geometry is Blender Z-up.',
    'root_total_net_displacement': (roots[-1] - roots[0]).tolist(),
    'root_total_horizontal_path_length': float(np.linalg.norm(root_delta[1:, [0, 2]], axis=1).sum()),
    'yaw_total_change_deg': float(yaw[-1] - yaw[0]),
    'max_root_horizontal_speed': float(root_horizontal_speed.max()),
    'max_root_horizontal_speed_to_frame': int(root_horizontal_speed.argmax()),
    'max_limb_speed': float(limb_max_speed.max()), 'max_limb_speed_to_frame': int(limb_max_speed.argmax()),
    'max_nonroot_speed': float(nonroot_max_speed.max()),
    'max_nonroot_speed_to_frame': int(nonroot_max_speed.argmax()),
    'max_nonroot_joint': str(nonroot_max_joint[nonroot_max_speed.argmax()]),
    'nominal': nominal, 'segments': segments, 'seams': seams, 'C_semantic_measurements': semantic,
}
(out / 'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({'tag': tag, 'frames': T, 'seams': seams, 'C_semantic_measurements': semantic}, ensure_ascii=False, indent=2))
