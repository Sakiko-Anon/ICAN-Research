import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from Quaternions import Quaternions
from unimate.utils.motion_utils import (
    compute_cont6d_params,
    compute_local_velocity,
    compute_rifke,
    fk_global_positions,
    recover_unimate_anim_from_rot,
)

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
PREVIOUS = PROJECT / 'experiments/unimate/20261204-farm-rig-5060-r01'
OLD_SHEEP = PROJECT / 'unimate/UniMate_Local/artifacts/farm_animals/Sheep'
ASSET = RUN / 'inputs/SheepChain'
FPS = 30


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quat_rotation(qs):
    return Rotation.from_quat(np.roll(qs, -1, axis=-1))


def wxyz(rotation):
    return np.roll(rotation.as_quat(), 1, axis=-1)


def inverse_tpos_rebase(rotations, cond):
    result = np.empty_like(rotations.qs)
    for j, parent in enumerate(cond['parents']):
        rest = quat_rotation(cond['tpos_local_rotations'][j])
        delta = quat_rotation(rotations.qs[:, j])
        if parent >= 0:
            parent_global = quat_rotation(cond['tpos_global_rotations'][parent])
            delta = parent_global.inv() * delta * parent_global
        result[:, j] = wxyz(delta * rest)
    return result


def decode_to_chain(path, source_cond, chain):
    motion = np.load(path).astype(np.float64)
    anim = recover_unimate_anim_from_rot(
        motion, source_cond['parents'], source_cond['tpos_offsets'])
    source_names = list(source_cond['joint_names'])
    target_names = list(chain['joint_names'])
    order = [source_names.index(name) for name in target_names]
    rotations = Quaternions(anim.rotations.qs[:, order].copy())
    root = anim.positions[:, 0].copy()
    facing = Quaternions(anim.orients.qs.copy())
    positions = fk_global_positions(
        rotations, chain['parents'], chain['tpos_offsets'], root)
    return {
        'positions': positions,
        'rotations': rotations,
        'facing': facing,
        'source_sha256': sha256(path),
        'source_path': str(path),
    }


def resample_prefix(reference, end):
    times = np.linspace(0.0, float(end), 60)
    source_times = np.arange(end + 1, dtype=np.float64)
    rotations = np.empty((60, len(reference['rotations'].qs[0]), 4))
    for j in range(rotations.shape[1]):
        qs = reference['rotations'].qs[:end + 1, j]
        qs = qs * np.where(qs[0, 0] < 0, -1.0, 1.0)
        rotations[:, j] = wxyz(Slerp(source_times, quat_rotation(qs))(times))
    facing_qs = reference['facing'].qs[:end + 1]
    facing_qs = facing_qs * np.where(facing_qs[0, 0] < 0, -1.0, 1.0)
    facing = Quaternions(wxyz(Slerp(source_times, quat_rotation(facing_qs))(times)))
    root = np.stack([
        np.interp(times, source_times, reference['positions'][:end + 1, 0, k])
        for k in range(3)
    ], axis=-1)
    rotations = Quaternions(rotations)
    positions = fk_global_positions(rotations, CHAIN['parents'], CHAIN['tpos_offsets'], root)
    return {
        'positions': positions,
        'rotations': rotations,
        'facing': facing,
        'source_path': reference['source_path'],
        'source_sha256': reference['source_sha256'],
    }


def features_from_poses(poses, chain, zero_first_velocity=False):
    positions = poses['positions']
    rotations = poses['rotations']
    facing = poses['facing']
    assert positions.shape[0] == rotations.shape[0] == facing.shape[0] == 60
    rifke = compute_rifke(positions, facing)
    cont = compute_cont6d_params(positions, rotations, chain['parents'], facing)[0]
    velocity = np.zeros((60, positions.shape[1], 3), dtype=np.float64)
    velocity[:-1] = compute_local_velocity(positions, facing)
    if zero_first_velocity:
        velocity[0] = 0.0
    return np.concatenate([rifke, cont, velocity], axis=-1)


def write_clip(name, poses):
    positions = poses['positions']
    local = inverse_tpos_rebase(poses['rotations'], CHAIN)
    facing = poses['facing'].qs
    np.savez(
        ASSET / 'motions' / f'Sheep-{name}.npz',
        global_positions=np.concatenate([positions, positions[-1:]], axis=0),
        local_rotations=np.concatenate([local, local[-1:]], axis=0),
        root_facing_quat=np.concatenate([facing, facing[-1:]], axis=0),
        fps=FPS,
    )


def linear_features(reference):
    first = {k: reference[k][0] for k in ('positions',)}
    rotations = reference['rotations'].qs[[0, -1]]
    signs = np.where(np.sum(rotations[0] * rotations[-1], axis=-1) < 0, -1.0, 1.0)
    rotations[-1] *= signs[:, None]
    times = np.linspace(0.0, 1.0, 60)
    qs = np.stack([
        wxyz(Slerp([0.0, 1.0], quat_rotation(rotations[:, j]))(times))
        for j in range(rotations.shape[1])
    ], axis=1)
    facing_qs = reference['facing'].qs[[0, -1]]
    if facing_qs[0, 0] * facing_qs[-1, 0] < 0:
        facing_qs[-1] *= -1
    facing = Quaternions(wxyz(Slerp([0.0, 1.0], quat_rotation(facing_qs))(np.linspace(0, 1, 60))))
    root = (1 - np.linspace(0, 1, 60))[:, None] * first['positions'][0] + np.linspace(0, 1, 60)[:, None] * reference['positions'][-1, 0]
    rotations = Quaternions(qs)
    positions = fk_global_positions(rotations, CHAIN['parents'], CHAIN['tpos_offsets'], root)
    return features_from_poses({'positions': positions, 'rotations': rotations, 'facing': facing}, CHAIN)


(ASSET / 'motions').mkdir(parents=True, exist_ok=True)
for name in ('cond.npy', 'Sheep.glb'):
    shutil.copy2(PREVIOUS / 'inputs/SheepChain' / name, ASSET / name)
CHAIN = np.load(ASSET / 'cond.npy', allow_pickle=True).item()['Sheep']
OLD = np.load(OLD_SHEEP / 'canonical/cond.npy', allow_pickle=True).item()['Sheep']
summary = json.loads((PREVIOUS / 'inputs/SheepChain/summary.json').read_text())
summary.update({
    'cond': str(ASSET / 'cond.npy'),
    'canonical_glb': str(ASSET / 'Sheep.glb'),
    'n_clips': 4,
    'notes': ['Unmodified SheepChain static rig/cond; four new keyframe-inbetween clips are references/counterfactuals, not measured Farm Animal Pack ground truth.'],
})
(ASSET / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
shutil.copy2(PREVIOUS / 'inputs/SheepChain/invariants.json', ASSET / 'invariants.json')

jump_path = PREVIOUS / 'outputs/Sheep_jump_up_finish_42/samples/motions/Sheep-jump_up-rep_0-0.npy'
graze_path = OLD_SHEEP / 'graze/samples/motions/Sheep-graze-rep_0-0.npy'
jump = decode_to_chain(jump_path, CHAIN, CHAIN)
graze = decode_to_chain(graze_path, OLD, CHAIN)
head = list(CHAIN['joint_names']).index('Head')
relative_head = graze['positions'][:, head] - graze['positions'][:, 0]
head_delta = np.linalg.norm(relative_head - relative_head[0], axis=-1)
bow_end = int(np.argmax(head_delta[10:51]) + 10)
bow = resample_prefix(graze, bow_end)
references = {'jump': jump, 'bow': bow}

(RUN / 'references').mkdir(exist_ok=True)
(RUN / 'controls/linear').mkdir(parents=True, exist_ok=True)
provenance = {
    'feature_frames': 60,
    'raw_pose_frames_per_input_clip': 61,
    'actual_output_frames': 60,
    'fps': FPS,
    'endpoint_velocity_policy': 'Both observed endpoint velocity channels are set to physical zero before denoising; raw scoring references retain their interior velocities.',
    'reference_notice': 'These are existing generated/processed clips, not newly measured Farm Animal Pack ground truth. Hidden interiors are used only for scoring and counterfactual verification.',
    'cases': {},
}
for case, reference in references.items():
    write_clip(case, reference)
    features = features_from_poses(reference, CHAIN)
    np.save(RUN / 'references' / f'{case}.npy', features)
    endpoint_features = features[[0, -1]].copy()
    endpoint_features[:, :, 9:12] = 0.0
    np.save(RUN / 'references' / f'{case}_endpoint_features.npy', endpoint_features)
    linear = linear_features(reference)
    np.save(RUN / 'controls/linear' / f'{case}.npy', linear)

    endpoint_only = {
        'positions': reference['positions'][[0, -1]],
        'rotations': Quaternions(reference['rotations'].qs[[0, -1]]),
        'facing': Quaternions(reference['facing'].qs[[0, -1]]),
    }
    np.savez(
        RUN / 'references' / f'{case}_endpoints.npz',
        global_positions=endpoint_only['positions'],
        local_rotations=endpoint_only['rotations'].qs,
        root_facing_quat=endpoint_only['facing'].qs,
        feature_frames=[0, 59],
        actual_output_frames=[0, 59],
    )
    endpoint_delta = np.linalg.norm(reference['positions'][-1] - reference['positions'][0], axis=-1)
    provenance['cases'][case] = {
        'source_path': reference['source_path'],
        'source_sha256': reference['source_sha256'],
        'reference_type': 'previous accepted Sheep finish 42, generated and pose-blended' if case == 'jump' else f'existing generated Sheep graze, prefix frames 0..{bow_end} resampled to 60 frames',
        'prompt': 'A sheep jumps up.' if case == 'jump' else 'A sheep lowers its head to graze.',
        'endpoint_mean_joint_position_distance': float(endpoint_delta.mean()),
        'endpoint_max_joint_position_distance': float(endpoint_delta.max()),
        'root_start_xyz': reference['positions'][0, 0].tolist(),
        'root_end_xyz': reference['positions'][-1, 0].tolist(),
        'root_facing_start_wxyz': reference['facing'].qs[0].tolist(),
        'root_facing_end_wxyz': reference['facing'].qs[-1].tolist(),
        'linear_max_abs_endpoint_error': float(max(
            np.abs(linear[0, :, :9] - features_from_poses(reference, CHAIN)[0, :, :9]).max(),
            np.abs(linear[-1, :, :9] - features_from_poses(reference, CHAIN)[-1, :, :9]).max(),
        )),
    }

for case in ('jump', 'bow'):
    reference = references[case]
    counterfactual = {
        'positions': reference['positions'].copy(),
        'rotations': Quaternions(reference['rotations'].qs.copy()),
        'facing': Quaternions(reference['facing'].qs.copy()),
    }
    counterfactual['positions'][1:-1] = reference['positions'][-2:0:-1]
    counterfactual['rotations'].qs[1:-1] = reference['rotations'].qs[-2:0:-1]
    counterfactual['facing'].qs[1:-1] = reference['facing'].qs[-2:0:-1]
    write_clip(f'{case}_cf', counterfactual)

for case in ('jump', 'bow', 'jump_cf', 'bow_cf'):
    base = case.removesuffix('_cf')
    spec = [{
        'asset': str(ASSET),
        'id': case,
        'clip': case,
        'prompt': provenance['cases'][base]['prompt'],
    }]
    (RUN / 'inputs' / f'{case}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
(RUN / 'inputs/text_jump.json').write_text(json.dumps([{
    'asset': str(ASSET), 'id': 'text_jump', 'clip': 'jump', 'prompt': 'A sheep jumps up.'
}], indent=2), encoding='utf-8')
(RUN / 'reference_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(json.dumps(provenance, indent=2))
