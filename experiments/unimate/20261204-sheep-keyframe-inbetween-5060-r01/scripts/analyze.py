import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from Animation import Animation, positions_global, rotations_global
from Quaternions import Quaternions
from unimate.utils.motion_utils import recover_unimate_anim_from_rot

RUN = Path(__file__).resolve().parents[1]
CHAIN = np.load(RUN / 'inputs/SheepChain/cond.npy', allow_pickle=True).item()['Sheep']
NAMES = list(CHAIN['joint_names'])
REST_HEIGHT = 1.124968933


class RotationArray:
    def __init__(self, qs):
        self.qs = np.asarray(qs)

    def __getitem__(self, item):
        return RotationArray(self.qs[item])


def rotation(qs):
    return RotationArray(qs)


def angles(a, b):
    qa = a.qs if isinstance(a, RotationArray) else np.asarray(a)
    qb = b.qs if isinstance(b, RotationArray) else np.asarray(b)
    shape = qa.shape[:-1]
    ra = Rotation.from_quat(np.roll(qa.reshape(-1, 4), -1, axis=-1))
    rb = Rotation.from_quat(np.roll(qb.reshape(-1, 4), -1, axis=-1))
    return np.degrees((ra.inv() * rb).magnitude()).reshape(shape)


def decode(features):
    anim = recover_unimate_anim_from_rot(
        features.astype(np.float64), CHAIN['parents'], CHAIN['tpos_offsets'])
    return {
        'positions': positions_global(anim),
        'local': rotation(anim.rotations.qs),
        'global': rotation(rotations_global(anim).qs),
        'facing': rotation(anim.orients.qs),
        'root': anim.positions[:, 0],
    }


def longest(mask):
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion_path(tag):
    if tag == 'jump_text_42':
        folder = RUN / f'outputs/{tag}/samples/motions'
    else:
        folder = RUN / f'outputs/{tag}/samples/inbetween/motions'
    paths = [p for p in folder.glob('*-rep_0-0.npy') if '-gt_' not in p.name]
    assert len(paths) == 1, (tag, paths)
    return paths[0]


def endpoint_metrics(pred, target):
    indices = [0, -1]
    pos_error = np.linalg.norm(pred['positions'][indices] - target['positions'], axis=-1)
    root_error = pred['root'][indices] - target['positions'][:, 0]
    local = angles(pred['local'][indices], target['local'])
    global_rot = angles(pred['global'][indices], target['global'])
    facing = angles(pred['facing'][indices], target['facing'])
    return {
        'joint_position_mean': float(pos_error.mean()),
        'joint_position_max': float(pos_error.max()),
        'joint_position_per_frame_mean': pos_error.mean(axis=1).tolist(),
        'root_position_l2': np.linalg.norm(root_error, axis=-1).tolist(),
        'root_position_xyz_error': root_error.tolist(),
        'root_xz_l2': np.linalg.norm(root_error[:, [0, 2]], axis=-1).tolist(),
        'root_y_abs': np.abs(root_error[:, 1]).tolist(),
        'local_rotation_mean_deg': float(local.mean()),
        'local_rotation_max_deg': float(local.max()),
        'local_rotation_per_frame_mean_deg': local.mean(axis=1).tolist(),
        'global_rotation_mean_deg': float(global_rot.mean()),
        'global_rotation_max_deg': float(global_rot.max()),
        'root_bone_rotation_deg': local[:, 0].tolist(),
        'root_facing_deg': facing.tolist(),
    }


def internal_metrics(pred, reference):
    pos_error = np.linalg.norm(pred['positions'][1:-1] - reference['positions'][1:-1], axis=-1)
    local = angles(pred['local'][1:-1], reference['local'][1:-1])
    global_rot = angles(pred['global'][1:-1], reference['global'][1:-1])
    return {
        'note': 'Descriptive error to one existing generated reference; the hidden interior is not unique ground truth.',
        'joint_position_mean': float(pos_error.mean()),
        'joint_position_rmse': float(np.sqrt(np.mean(pos_error ** 2))),
        'joint_position_max': float(pos_error.max()),
        'local_rotation_mean_deg': float(local.mean()),
        'local_rotation_max_deg': float(local.max()),
        'global_rotation_mean_deg': float(global_rot.mean()),
        'global_rotation_max_deg': float(global_rot.max()),
    }


def continuity(pred):
    pos_steps = np.linalg.norm(np.diff(pred['positions'], axis=0), axis=-1)
    rot_steps = angles(pred['local'][:-1], pred['local'][1:])
    return {
        'adjacent_joint_position_mean': float(pos_steps.mean()),
        'adjacent_joint_position_p99': float(np.percentile(pos_steps, 99)),
        'adjacent_joint_position_max': float(pos_steps.max()),
        'adjacent_joint_position_max_to_frame': int(np.unravel_index(pos_steps.argmax(), pos_steps.shape)[0] + 1),
        'adjacent_local_rotation_mean_deg': float(rot_steps.mean()),
        'adjacent_local_rotation_p99_deg': float(np.percentile(rot_steps, 99)),
        'adjacent_local_rotation_max_deg': float(rot_steps.max()),
        'adjacent_local_rotation_max_to_frame': int(np.unravel_index(rot_steps.argmax(), rot_steps.shape)[0] + 1),
    }


def recognizability(case, pred):
    if case == 'jump':
        feet = [NAMES.index(name) for name in ('FrontFoot.L', 'FrontFoot.R', 'BackFoot.L', 'BackFoot.R')]
        foot_z = pred['positions'][:, feet, 1]
        baseline = foot_z[[0, -1]].mean(axis=0)
        airborne = foot_z > baseline + 0.05 * REST_HEIGHT
        all_airborne = airborne.all(axis=1)
        return {
            'root_height_range': float(np.ptp(pred['root'][:, 1])),
            'all_four_joint_airborne_frames': int(all_airborne.sum()),
            'all_four_joint_longest_airborne_frames': int(longest(all_airborne)),
            'all_four_joint_airborne_interval_note': 'Skeleton-joint proxy only; final media uses evaluated skin.',
            'per_foot_max_height_above_endpoint_mean': (foot_z.max(axis=0) - baseline).tolist(),
            'maximum_mean_joint_height_above_endpoints': float(np.max(pred['positions'][:, :, 1].mean(1) - pred['positions'][[0, -1], :, 1].mean())),
        }
    head = NAMES.index('Head')
    neck = NAMES.index('Neck')
    relative = pred['positions'][:, head] - pred['root']
    return {
        'head_root_net_displacement_l2': float(np.linalg.norm(relative[-1] - relative[0])),
        'head_root_max_excursion_from_start': float(np.linalg.norm(relative - relative[0], axis=-1).max()),
        'head_root_net_vertical_change': float(relative[-1, 1] - relative[0, 1]),
        'head_root_vertical_range': float(np.ptp(relative[:, 1])),
        'neck_local_net_rotation_deg': float(angles(pred['local'][0, neck], pred['local'][-1, neck])),
    }


def target_for(case):
    data = np.load(RUN / f'references/{case}_endpoints.npz')
    return {
        'positions': data['global_positions'],
        'local': rotation(data['local_rotations']),
        'global': rotation(rotations_global(Animation(
            rotations=Quaternions(data['local_rotations']),
            positions=np.broadcast_to(CHAIN['tpos_offsets'], (2, len(NAMES), 3)),
            orients=Quaternions.id(0), offsets=CHAIN['tpos_offsets'], parents=CHAIN['parents'])).qs),
        'facing': rotation(data['root_facing_quat']),
    }


references = {case: decode(np.load(RUN / f'references/{case}.npy')) for case in ('jump', 'bow')}
targets = {case: target_for(case) for case in ('jump', 'bow')}
tags = [f'{case}_{mode}_{seed}' for case in ('jump', 'bow') for mode in ('raw', 'aligned') for seed in (42, 43)]
tags += ['jump_text_42', 'jump_cf_aligned_42', 'bow_cf_aligned_42']
results = {}
per_frame_rows = []
for tag in tags:
    case = 'jump' if tag.startswith('jump') else 'bow'
    path = motion_path(tag)
    features = np.load(path)
    assert features.shape == (60, len(NAMES), 12) and np.isfinite(features).all()
    pred = decode(features)
    result = {
        'case': case,
        'source_motion': str(path),
        'source_motion_sha256': sha256(path),
        'shape_T_J_D': list(features.shape),
        'endpoint': endpoint_metrics(pred, targets[case]),
        'internal_vs_reference': internal_metrics(pred, references[case]),
        'continuity': continuity(pred),
        'recognizability': recognizability(case, pred),
    }
    if tag != 'jump_text_42':
        audit_path = path.parents[1] / 'security_audit.json'
        audit = json.loads(audit_path.read_text())
        assert audit['status'] == 'completed' and audit['denoise_calls'] == 50
        assert audit['resolved_keep_feature_indices'] == [0, 59]
        assert audit['nonkeep_nonzero_count'] == 0
        observed = np.load(path.parents[1] / 'observed_x1_raw.npy')
        observed_normalized = np.load(path.parents[1] / 'observed_x1_normalized.npy')
        mask = np.load(path.parents[1] / 'keep_mask.npy')
        assert observed.shape == (1, 71, 12, 60) and mask.shape == (1, 1, 1, 60)
        assert np.count_nonzero(observed_normalized[:, :, :, 1:59]) == 0
        assert np.abs(observed[:, :, 9:12, [0, 59]]).max() < 1e-6
        reference_features = np.load(RUN / f'references/{case}.npy')
        observed_endpoints = observed[0, :len(NAMES), :9][:, :, [0, 59]].transpose(2, 0, 1)
        observation_feature_error = float(np.abs(observed_endpoints - reference_features[[0, 59], :, :9]).max())
        assert observation_feature_error < 1e-5, observation_feature_error
        result['observation_endpoint_position_rotation_max_abs_error'] = observation_feature_error
        result['observation_audit'] = audit
    results[tag] = result
    pos_error = np.linalg.norm(pred['positions'] - references[case]['positions'], axis=-1)
    local_error = angles(pred['local'], references[case]['local'])
    for frame in range(60):
        per_frame_rows.append({
            'tag': tag,
            'frame': frame,
            'mean_joint_position_error_to_reference': float(pos_error[frame].mean()),
            'max_joint_position_error_to_reference': float(pos_error[frame].max()),
            'mean_local_rotation_error_to_reference_deg': float(local_error[frame].mean()),
            'root_x': float(pred['root'][frame, 0]),
            'root_y': float(pred['root'][frame, 1]),
            'root_z': float(pred['root'][frame, 2]),
        })

control_results = {}
for case in ('jump', 'bow'):
    for variant in ('reference', 'linear'):
        source = RUN / ('references' if variant == 'reference' else 'controls/linear') / f'{case}.npy'
        pred = decode(np.load(source))
        control_results[f'{case}_{variant}'] = {
            'source_motion': str(source),
            'endpoint': endpoint_metrics(pred, targets[case]),
            'internal_vs_reference': internal_metrics(pred, references[case]),
            'continuity': continuity(pred),
            'recognizability': recognizability(case, pred),
        }

counterfactuals = {}
for case in ('jump', 'bow'):
    original = motion_path(f'{case}_aligned_42')
    changed = motion_path(f'{case}_cf_aligned_42')
    a = np.load(original)
    b = np.load(changed)
    equal = bool(np.array_equal(a, b))
    original_input = np.load(RUN / f'inputs/SheepChain/motions/Sheep-{case}.npz')
    changed_input = np.load(RUN / f'inputs/SheepChain/motions/Sheep-{case}_cf.npz')
    hidden_input_difference = float(np.abs(
        original_input['global_positions'][1:59] - changed_input['global_positions'][1:59]).max())
    assert hidden_input_difference > 0
    counterfactuals[case] = {
        'seed': 42,
        'hidden_input_max_abs_position_difference': hidden_input_difference,
        'original': str(original),
        'changed_hidden_interior': str(changed),
        'bitwise_identical_output': equal,
        'max_abs_output_difference': float(np.abs(a - b).max()),
        'original_sha256': sha256(original),
        'changed_sha256': sha256(changed),
        'same_observed_endpoints': bool(np.array_equal(
            np.load(original.parents[1] / 'observed_x1_normalized.npy'),
            np.load(changed.parents[1] / 'observed_x1_normalized.npy'))),
    }

report = {
    'status': 'PASS',
    'coordinate_system': 'UniMate canonical coordinates, Y up',
    'frames': 60,
    'fps': 30,
    'results': results,
    'control_results': control_results,
    'counterfactual_hidden_interior_controls': counterfactuals,
}
(RUN / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
with (RUN / 'per_frame_metrics.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(per_frame_rows[0]))
    writer.writeheader()
    writer.writerows(per_frame_rows)
print(json.dumps({'status': 'PASS', 'runs': len(results), 'counterfactuals': counterfactuals}, indent=2))
