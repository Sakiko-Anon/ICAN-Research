import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from Quaternions import Quaternions
from unimate.utils.motion_utils import recover_unimate_anim_from_rot

RUN = Path(__file__).resolve().parents[1]
CHAIN = np.load(RUN / 'inputs/SheepChain/cond.npy', allow_pickle=True).item()['Sheep']
NAMES = list(CHAIN['joint_names'])
PROVENANCE = json.loads((RUN / 'reference_provenance.json').read_text())
MODEL_GROUPS = ['a', 'b'] + (['d'] if (RUN / 'outputs/d_42/samples/performance.json').is_file() else [])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(features):
    anim = recover_unimate_anim_from_rot(
        features.astype(np.float64), CHAIN['parents'], CHAIN['tpos_offsets'])
    positions = np.empty((len(features), len(NAMES), 3))
    from Animation import positions_global
    positions[:] = positions_global(anim)
    return {'positions': positions, 'local': anim.rotations.qs, 'facing': anim.orients.qs, 'root': anim.positions[:, 0]}


def angles(a, b):
    shape = a.shape[:-1]
    ra = Rotation.from_quat(np.roll(a.reshape(-1, 4), -1, axis=-1))
    rb = Rotation.from_quat(np.roll(b.reshape(-1, 4), -1, axis=-1))
    return np.degrees((ra.inv() * rb).magnitude()).reshape(shape)


def motion_path(tag):
    folder = RUN / f'outputs/{tag}/samples/inbetween/motions'
    paths = [p for p in folder.glob('*-rep_0-0.npy') if '-gt_' not in p.name]
    assert len(paths) == 1, (tag, paths)
    return paths[0]


def observed_metrics(pred, sparse, frames):
    pos = np.linalg.norm(pred['positions'][frames] - sparse['global_positions'], axis=-1)
    root = pred['root'][frames] - sparse['global_positions'][:, 0]
    local = angles(pred['local'][frames], sparse['local_rotations'])
    facing = angles(pred['facing'][frames], sparse['root_facing_quat'])
    return {
        'frames': frames,
        'joint_position_mean': float(pos.mean()),
        'joint_position_max': float(pos.max()),
        'root_position_l2_per_observed_frame': np.linalg.norm(root, axis=-1).tolist(),
        'root_position_l2_max': float(np.linalg.norm(root, axis=-1).max()),
        'root_xz_l2_max': float(np.linalg.norm(root[:, [0, 2]], axis=-1).max()),
        'root_y_abs_max': float(np.abs(root[:, 1]).max()),
        'local_rotation_mean_deg': float(local.mean()),
        'local_rotation_max_deg': float(local.max()),
        'root_facing_deg_per_observed_frame': facing.tolist(),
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
        'per_frame_mean_joint_position': pos.mean(axis=1).tolist(),
    }


reference = decode(np.load(RUN / 'references/finish42_evaluation_only.npy'))
results = {}
rows = []
for group in MODEL_GROUPS:
    for seed in (42, 43):
        tag = f'{group}_{seed}'
        path = motion_path(tag)
        features = np.load(path)
        assert features.shape == (60, len(NAMES), 12) and np.isfinite(features).all()
        pred = decode(features)
        frames = PROVENANCE['groups'][group]['observed_frames']
        sparse = np.load(RUN / f'references/sparse_{group}.npz')
        audit_path = path.parents[1] / 'security_audit.json'
        audit = json.loads(audit_path.read_text())
        assert audit['status'] == 'completed' and audit['denoise_calls'] == 50
        assert audit['resolved_keep_feature_indices'] == frames
        assert audit['nonkeep_nonzero_count'] == 0
        assert audit['final_root_projection_error_world_xz'] < 1e-5
        observed = np.load(path.parents[1] / 'observed_x1_raw.npy')
        normalized = np.load(path.parents[1] / 'observed_x1_normalized.npy')
        mask = np.load(path.parents[1] / 'keep_mask.npy')[0, 0, 0]
        assert observed.shape == (1, 71, 12, 60) and mask.shape == (60,)
        assert np.array_equal(np.where(mask)[0], np.array(frames))
        assert np.count_nonzero(normalized[:, :, :, ~mask]) == 0
        assert np.abs(observed[:, :, 9:12, mask]).max() < 1e-6
        sparse_features = np.load(RUN / f'references/observed_features_{group}.npy')
        actual = observed[0, :len(NAMES)][:, :, frames].transpose(2, 0, 1)
        feature_error = float(np.abs(actual - sparse_features).max())
        assert feature_error < 1e-5, feature_error
        results[tag] = {
            'group': group,
            'seed': seed,
            'source_motion': str(path),
            'source_motion_sha256': sha256(path),
            'shape_T_J_D': list(features.shape),
            'observed_pose_error': observed_metrics(pred, sparse, frames),
            'observation_feature_max_abs_error': feature_error,
            'observation_audit': audit,
            'internal_vs_synthetic_reference': internal_metrics(pred, reference),
        }
        for frame in range(60):
            rows.append({
                'tag': tag,
                'frame': frame,
                'root_x_unimate': float(pred['root'][frame, 0]),
                'root_y_unimate': float(pred['root'][frame, 1]),
                'root_z_unimate': float(pred['root'][frame, 2]),
                'mean_joint_position_error_to_synthetic_reference': float(
                    np.linalg.norm(pred['positions'][frame] - reference['positions'][frame], axis=-1).mean()),
            })

counterfactuals = {}
for group in MODEL_GROUPS:
    original = motion_path(f'{group}_42')
    changed = motion_path(f'{group}_cf_42')
    a, b = np.load(original), np.load(changed)
    original_input = np.load(RUN / f'inputs/SheepChain/motions/Sheep-{group}.npz')
    changed_input = np.load(RUN / f'inputs/SheepChain/motions/Sheep-{group}_cf.npz')
    frames = PROVENANCE['groups'][group]['observed_frames']
    hidden = np.ones(61, dtype=bool)
    hidden[frames] = False
    hidden[60] = False
    hidden_difference = float(np.abs(
        original_input['global_positions'][hidden] - changed_input['global_positions'][hidden]).max())
    assert hidden_difference > 0
    counterfactuals[group] = {
        'seed': 42,
        'hidden_loader_input_max_abs_position_difference': hidden_difference,
        'bitwise_identical_output': bool(np.array_equal(a, b)),
        'max_abs_output_difference': float(np.abs(a - b).max()),
        'same_observed_tensor': bool(np.array_equal(
            np.load(original.parents[1] / 'observed_x1_normalized.npy'),
            np.load(changed.parents[1] / 'observed_x1_normalized.npy'))),
        'original_sha256': sha256(original),
        'changed_hidden_loader_sha256': sha256(changed),
    }
    assert counterfactuals[group]['bitwise_identical_output']
    assert counterfactuals[group]['same_observed_tensor']

controls = {}
for tag, source in [('reference', RUN / 'references/finish42_evaluation_only.npy'),
                    ('c_slerp', RUN / 'controls/c_slerp.npy'),
                    ('c_smooth', RUN / 'controls/c_smooth.npy'),
                    ('d_slerp', RUN / 'controls/d_slerp.npy'),
                    ('d_smooth', RUN / 'controls/d_smooth.npy')]:
    pred = decode(np.load(source))
    controls[tag] = {'source_motion': str(source), 'internal_vs_synthetic_reference': internal_metrics(pred, reference)}

report = {
    'status': 'PASS',
    'coordinate_system': 'UniMate canonical Y up; final physical metrics are evaluated separately after Blender GLB reimport.',
    'frames': 60,
    'fps': 30,
    'results': results,
    'controls': controls,
    'counterfactual_hidden_loader_controls': counterfactuals,
}
(RUN / 'metrics_internal.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
with (RUN / 'per_frame_internal.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({'status': 'PASS', 'model_results': list(results), 'counterfactuals': counterfactuals}, indent=2))
