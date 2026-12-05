import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from unimate.utils.motion_utils import recover_unimate_anim_from_rot

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
PREVIOUS = PROJECT / 'experiments/unimate/20261204-sheep-natural-jump-5060-r01'
CHAIN = np.load(RUN / 'inputs/SheepChain/cond.npy', allow_pickle=True).item()['Sheep']
NAMES = list(CHAIN['joint_names'])
PROVENANCE = json.loads((RUN / 'reference_provenance.json').read_text())
FRAMES = PROVENANCE['observed_frames']
GROUPS = ('z', 'e')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(features):
    anim = recover_unimate_anim_from_rot(
        features.astype(np.float64), CHAIN['parents'], CHAIN['tpos_offsets'])
    from Animation import positions_global
    return {
        'positions': positions_global(anim),
        'local': anim.rotations.qs,
        'facing': anim.orients.qs,
        'root': anim.positions[:, 0],
    }


def angles(a, b):
    shape = a.shape[:-1]
    ra = Rotation.from_quat(np.roll(a.reshape(-1, 4), -1, axis=-1))
    rb = Rotation.from_quat(np.roll(b.reshape(-1, 4), -1, axis=-1))
    return np.degrees((ra.inv() * rb).magnitude()).reshape(shape)


def motion_path(tag, root=RUN):
    folder = root / f'outputs/{tag}/samples/inbetween/motions'
    paths = [p for p in folder.glob('*-rep_0-0.npy') if '-gt_' not in p.name]
    assert len(paths) == 1, (tag, paths)
    return paths[0]


def observed_metrics(pred, sparse, frames):
    root = pred['root'][frames] - sparse['global_positions'][:, 0]
    local = angles(pred['local'][frames], sparse['local_rotations'])
    facing = angles(pred['facing'][frames], sparse['root_facing_quat'])
    return {
        'frames': frames,
        'root_position_l2_per_observed_frame': np.linalg.norm(root, axis=-1).tolist(),
        'root_xz_l2_max': float(np.linalg.norm(root[:, [0, 2]], axis=-1).max()),
        'root_y_abs_max': float(np.abs(root[:, 1]).max()),
        'local_rotation_max_deg': float(local.max()),
        'root_facing_max_deg': float(facing.max()),
    }


def internal_metrics(pred, reference):
    pos = np.linalg.norm(pred['positions'] - reference['positions'], axis=-1)
    local = angles(pred['local'], reference['local'])
    return {
        'note': 'Descriptive comparison with the declared synthetic finish 42 reference, not unique or measured ground truth.',
        'joint_position_mean': float(pos.mean()),
        'joint_position_max': float(pos.max()),
        'local_rotation_mean_deg': float(local.mean()),
        'local_rotation_max_deg': float(local.max()),
    }


reference = decode(np.load(RUN / 'references/finish42_evaluation_only.npy'))
results = {}
rows = []
velocity_rows = []
for group in GROUPS:
    for seed in (42, 43):
        tag = f'{group}_{seed}'
        path = motion_path(tag)
        features = np.load(path)
        assert features.shape == (60, len(NAMES), 12) and np.isfinite(features).all()
        pred = decode(features)
        sparse_path = RUN / 'references/sparse_d.npz'
        with np.load(sparse_path) as data:
            sparse = {key: data[key].copy() for key in (
                'global_positions', 'local_rotations', 'root_facing_quat')}
        sample_dir = path.parents[1]
        audit = json.loads((sample_dir / 'security_audit.json').read_text())
        assert audit['status'] == 'completed' and audit['denoise_calls'] == 50
        assert audit['resolved_keep_feature_indices'] == FRAMES
        assert audit['nonkeep_nonzero_count'] == 0
        assert audit['final_root_projection_error_world_xz'] < 1e-5
        observed = np.load(sample_dir / 'observed_x1_raw.npy')
        normalized = np.load(sample_dir / 'observed_x1_normalized.npy')
        mask = np.load(sample_dir / 'keep_mask.npy')[0, 0, 0]
        assert observed.shape == (1, 71, 12, 60) and mask.shape == (60,)
        assert np.array_equal(np.where(mask)[0], np.array(FRAMES))
        assert np.count_nonzero(normalized[:, :, :, ~mask]) == 0
        actual = observed[0, :len(NAMES)][:, :, FRAMES].transpose(2, 0, 1)
        sparse_features = np.load(PROVENANCE['groups'][group]['features'])
        feature_error = float(np.abs(actual - sparse_features).max())
        assert feature_error < 1e-5, feature_error
        velocities = actual[:, :, 9:12]
        velocity_nonzero = np.linalg.norm(velocities, axis=-1) > 1e-8
        if group == 'z':
            assert np.abs(velocities).max() < 1e-6
        else:
            assert np.count_nonzero(velocity_nonzero[1:4]) > 0
            assert np.count_nonzero(velocity_nonzero[[0, 4]]) == 0
        for row, frame in enumerate(FRAMES):
            for joint, name in enumerate(NAMES):
                velocity = velocities[row, joint]
                velocity_rows.append({
                    'tag': tag, 'group': group, 'seed': seed, 'frame': frame,
                    'joint_index': joint, 'joint_name': name, 'is_root': joint == 0,
                    'local_vx_per_frame': float(velocity[0]),
                    'local_vy_per_frame': float(velocity[1]),
                    'local_vz_per_frame': float(velocity[2]),
                    'local_speed_per_frame': float(np.linalg.norm(velocity)),
                    'nonzero': bool(velocity_nonzero[row, joint]),
                })
        results[tag] = {
            'group': group,
            'seed': seed,
            'source_motion': str(path),
            'source_motion_sha256': sha256(path),
            'shape_T_J_D': list(features.shape),
            'observed_pose_error': observed_metrics(pred, sparse, FRAMES),
            'observation_feature_max_abs_error': feature_error,
            'observed_root_nonzero_velocity_frames': [
                frame for row, frame in enumerate(FRAMES) if velocity_nonzero[row, 0]],
            'observed_nonroot_nonzero_joints_by_frame': {
                str(frame): [NAMES[j] for j in range(1, len(NAMES)) if velocity_nonzero[row, j]]
                for row, frame in enumerate(FRAMES)},
            'observed_max_abs_root_velocity': float(np.abs(velocities[:, 0]).max()),
            'observed_max_abs_nonroot_velocity': float(np.abs(velocities[:, 1:]).max()),
            'observation_audit': audit,
            'internal_vs_synthetic_reference': internal_metrics(pred, reference),
        }
        for frame in range(60):
            rows.append({
                'tag': tag, 'frame': frame,
                'root_x_unimate': float(pred['root'][frame, 0]),
                'root_y_unimate': float(pred['root'][frame, 1]),
                'root_z_unimate': float(pred['root'][frame, 2]),
                'mean_joint_position_error_to_synthetic_reference': float(
                    np.linalg.norm(pred['positions'][frame] - reference['positions'][frame], axis=-1).mean()),
            })

invariance = {}
previous_consistency = {}
for seed in (42, 43):
    zdir = motion_path(f'z_{seed}').parents[1]
    edir = motion_path(f'e_{seed}').parents[1]
    zraw = np.load(zdir / 'observed_x1_raw.npy')
    eraw = np.load(edir / 'observed_x1_raw.npy')
    znorm = np.load(zdir / 'observed_x1_normalized.npy')
    enorm = np.load(edir / 'observed_x1_normalized.npy')
    zaudit = results[f'z_{seed}']['observation_audit']
    eaudit = results[f'e_{seed}']['observation_audit']
    zargs = json.loads((zdir.parent / 'performance.json').read_text())['arguments']
    eargs = json.loads((edir.parent / 'performance.json').read_text())['arguments']
    argument_keys = sorted(set(zargs) | set(eargs))
    different_arguments = {
        key: [zargs.get(key), eargs.get(key)] for key in argument_keys
        if zargs.get(key) != eargs.get(key)}
    assert set(different_arguments) <= {'output_dir', 'test_cases_json'}, different_arguments
    checks = {
        'mask_bitwise_identical': bool(np.array_equal(
            np.load(zdir / 'keep_mask.npy'), np.load(edir / 'keep_mask.npy'))),
        'raw_nonvelocity_bitwise_identical': bool(np.array_equal(zraw[:, :, :9], eraw[:, :, :9])),
        'normalized_nonvelocity_bitwise_identical': bool(np.array_equal(znorm[:, :, :9], enorm[:, :, :9])),
        'nonobserved_slots_both_strictly_zero': bool(
            np.count_nonzero(znorm[:, :, :, ~np.load(zdir / 'keep_mask.npy')[0, 0, 0]]) == 0
            and np.count_nonzero(enorm[:, :, :, ~np.load(edir / 'keep_mask.npy')[0, 0, 0]]) == 0),
        'initial_noise_bitwise_identical': bool(np.array_equal(
            np.load(zdir / 'initial_noise.npy'), np.load(edir / 'initial_noise.npy'))),
        'condition_tensor_hashes_identical': zaudit['condition_tensor_sha256'] == eaudit['condition_tensor_sha256'],
        'root_xz_target_identical': zaudit['target_root_delta_world_xz'] == eaudit['target_root_delta_world_xz'],
        'projected_frames_identical': zaudit['projected_velocity_frames'] == eaudit['projected_velocity_frames'],
        'ode_steps_identical': zaudit['num_ode_steps'] == eaudit['num_ode_steps'] == 50,
        'all_arguments_except_paths_identical': True,
    }
    assert all(checks.values()), checks
    invariance[str(seed)] = {
        **checks,
        'different_arguments_only_output_and_input_json': different_arguments,
        'velocity_max_abs_difference': float(np.abs(zraw[:, :, 9:12] - eraw[:, :, 9:12]).max()),
        'velocity_changed_value_count': int(np.count_nonzero(zraw[:, :, 9:12] != eraw[:, :, 9:12])),
        'target_root_delta_world_xz': zaudit['target_root_delta_world_xz'],
    }
    zpath = motion_path(f'z_{seed}')
    previous_path = motion_path(f'd_{seed}', PREVIOUS)
    zmotion = np.load(zpath)
    previous_motion = np.load(previous_path)
    bitwise = bool(np.array_equal(zmotion, previous_motion))
    previous_consistency[str(seed)] = {
        'current_z': str(zpath), 'current_z_sha256': sha256(zpath),
        'previous_d': str(previous_path), 'previous_d_sha256': sha256(previous_path),
        'bitwise_identical': bitwise,
        'max_abs_difference': float(np.abs(zmotion - previous_motion).max()),
        'zero_observed_features_match_previous_d_bitwise': bool(np.array_equal(
            np.load(zdir / 'observed_x1_normalized.npy'),
            np.load(previous_path.parents[1] / 'observed_x1_normalized.npy'))),
    }
    assert bitwise, previous_consistency[str(seed)]
    assert previous_consistency[str(seed)]['zero_observed_features_match_previous_d_bitwise']

counterfactuals = {}
for group in GROUPS:
    original = motion_path(f'{group}_42')
    changed = motion_path(f'{group}_cf_42')
    a, b = np.load(original), np.load(changed)
    with np.load(RUN / f'inputs/SheepChain/motions/Sheep-{group}.npz') as data:
        original_hidden = data['global_positions'].copy()
    with np.load(RUN / f'inputs/SheepChain/motions/Sheep-{group}_cf.npz') as data:
        changed_hidden = data['global_positions'].copy()
    hidden = np.ones(61, dtype=bool)
    hidden[FRAMES] = False
    hidden[60] = False
    hidden_difference = float(np.abs(original_hidden[hidden] - changed_hidden[hidden]).max())
    assert hidden_difference > 0
    counterfactuals[group] = {
        'seed': 42,
        'hidden_loader_input_max_abs_position_difference': hidden_difference,
        'bitwise_identical_output': bool(np.array_equal(a, b)),
        'max_abs_output_difference': float(np.abs(a - b).max()),
        'same_observed_tensor': bool(np.array_equal(
            np.load(original.parents[1] / 'observed_x1_normalized.npy'),
            np.load(changed.parents[1] / 'observed_x1_normalized.npy'))),
        'same_initial_noise': bool(np.array_equal(
            np.load(original.parents[1] / 'initial_noise.npy'),
            np.load(changed.parents[1] / 'initial_noise.npy'))),
        'original_sha256': sha256(original),
        'changed_hidden_loader_sha256': sha256(changed),
        'interpretation': 'Reusable hidden-loader counterfactual passes within this wrapper; it rules out this loader-hidden-input leak, not every conceivable leak.',
    }
    assert counterfactuals[group]['bitwise_identical_output']
    assert counterfactuals[group]['same_observed_tensor']
    assert counterfactuals[group]['same_initial_noise']

report = {
    'status': 'PASS',
    'scope': 'Technical identity and sampling audits; motion quality is evaluated separately after Blender reimport.',
    'coordinate_system': 'UniMate canonical Y up; velocity is destination-facing local one-frame displacement.',
    'physical_velocity_nonzero_threshold': 1e-8,
    'frames': 60, 'fps': 30,
    'results': results,
    'paired_single_variable_invariance': invariance,
    'previous_d_zero_velocity_consistency': previous_consistency,
    'counterfactual_hidden_loader_controls': counterfactuals,
}
(RUN / 'metrics_internal.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
with (RUN / 'per_frame_internal.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
with (RUN / 'observed_velocity_audit.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(velocity_rows[0]))
    writer.writeheader()
    writer.writerows(velocity_rows)
print(json.dumps({
    'status': 'PASS', 'model_results': list(results),
    'single_variable_invariance': invariance,
    'previous_d_consistency': previous_consistency,
    'counterfactuals': counterfactuals,
}, indent=2))
