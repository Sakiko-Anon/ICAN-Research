import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
skin = json.loads((RUN / 'exports/skin_metrics.json').read_text())
internal = json.loads((RUN / 'metrics_internal.json').read_text())
provenance = json.loads((RUN / 'reference_provenance.json').read_text())
with np.load(RUN / 'references/estimated_observed_velocities.npz') as data:
    velocity = data['local_velocity'].copy()
names = provenance['joint_names']
joints = []
for joint, name in enumerate(names):
    joints.append({
        'joint_index': joint,
        'joint_name': name,
        'is_root': joint == 0,
        'nonzero_by_frame': {str(frame): bool(np.linalg.norm(velocity[row, joint]) > 1e-8)
                             for row, frame in enumerate(provenance['observed_frames'])},
        'max_abs_xyz_by_frame': {str(frame): np.abs(velocity[row, joint]).max().item()
                                 for row, frame in enumerate(provenance['observed_frames'])},
        'xyz_by_frame': {str(frame): velocity[row, joint].tolist()
                         for row, frame in enumerate(provenance['observed_frames'])},
    })
summary_rows = []
for joint in joints:
    row = {'joint_index': joint['joint_index'], 'joint_name': joint['joint_name'], 'is_root': joint['is_root']}
    for frame in provenance['observed_frames']:
        row[f'frame_{frame}_nonzero'] = joint['nonzero_by_frame'][str(frame)]
        row[f'frame_{frame}_max_abs_xyz_per_frame'] = joint['max_abs_xyz_by_frame'][str(frame)]
    summary_rows.append(row)
with (RUN / 'exports/joint_velocity_summary.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
    writer.writeheader()
    writer.writerows(summary_rows)
keys = (
    'root_peak_z_blender', 'root_peak_frame', 'root_peak_above_endpoint_mean',
    'all_four_skin_airborne_intervals', 'main_valid_airborne_interval',
    'max_adjacent_root_displacement', 'max_adjacent_root_displacement_to_frame',
    'max_adjacent_vertex_displacement', 'max_adjacent_vertex_displacement_to_frame',
    'focus_27_29', 'terminal_root_height_change_58_to_59',
    'terminal_root_displacement_58_to_59', 'last5_root_z',
    'last5_max_adjacent_root_height_change', 'last3_all_feet_within_landing_threshold',
    'max_ground_penetration', 'max_ground_penetration_frame',
    'worst_frame_p99_edge_stretch', 'max_edge_stretch', 'criteria', 'glb_sha256',
)
summary = {
    'estimator': provenance['estimator'],
    'joint_observed_velocity': joints,
    'skin': {tag: {key: values[key] for key in keys} for tag, values in skin.items()},
    'observed_pose': {tag: {
        'root_y_abs_max': values['observed_pose_error']['root_y_abs_max'],
        'root_xz_l2_max': values['observed_pose_error']['root_xz_l2_max'],
        'local_rotation_max_deg': values['observed_pose_error']['local_rotation_max_deg'],
        'final_root_projection_error_world_xz': values['observation_audit']['final_root_projection_error_world_xz'],
        'source_motion_sha256': values['source_motion_sha256'],
    } for tag, values in internal['results'].items()},
    'invariance': internal['paired_single_variable_invariance'],
    'previous_d': internal['previous_d_zero_velocity_consistency'],
    'counterfactuals': internal['counterfactual_hidden_loader_controls'],
}
(RUN / 'exports/report_data.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
