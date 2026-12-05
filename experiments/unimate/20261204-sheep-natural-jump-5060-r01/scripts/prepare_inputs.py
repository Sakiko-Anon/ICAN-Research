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
RIG_SOURCE = PROJECT / 'experiments/unimate/20261204-farm-rig-5060-r01/inputs/SheepChain'
FINISH_SOURCE = PROJECT / 'experiments/unimate/20261204-farm-rig-5060-r01/outputs/Sheep_jump_up_finish_42/samples/motions/Sheep-jump_up-rep_0-0.npy'
ASSET = RUN / 'inputs/SheepChain'
FPS = 30
PROMPT = 'A sheep jumps up.'
GROUPS = {'a': [0, 59], 'b': [0, 28, 59], 'd': [0, 19, 28, 39, 59]}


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


def features_from_poses(poses, with_velocity):
    positions, rotations, facing = poses['positions'], poses['rotations'], poses['facing']
    rifke = compute_rifke(positions, facing)
    cont = compute_cont6d_params(positions, rotations, CHAIN['parents'], facing)[0]
    velocity = np.zeros((len(positions), positions.shape[1], 3), dtype=np.float64)
    if with_velocity:
        velocity[:-1] = compute_local_velocity(positions, facing)
    return np.concatenate([rifke, cont, velocity], axis=-1)


def subset(reference, frames):
    return {
        'positions': reference['positions'][frames].copy(),
        'rotations': Quaternions(reference['rotations'].qs[frames].copy()),
        'facing': Quaternions(reference['facing'].qs[frames].copy()),
    }


def loader_clip(sparse, frames, counterfactual=False):
    n = len(sparse['positions'])
    positions = np.repeat(sparse['positions'][:1], 61, axis=0)
    rotations = np.repeat(sparse['rotations'].qs[:1], 61, axis=0)
    facing = np.repeat(sparse['facing'].qs[:1], 61, axis=0)
    for frame, index in zip(frames, range(n)):
        positions[frame] = sparse['positions'][index]
        rotations[frame] = sparse['rotations'].qs[index]
        facing[frame] = sparse['facing'].qs[index]
    positions[-1] = positions[59]
    rotations[-1] = rotations[59]
    facing[-1] = facing[59]
    if counterfactual:
        hidden = np.ones(61, dtype=bool)
        hidden[frames] = False
        hidden[60] = False
        positions[hidden] += np.array([0.31, 0.23, -0.27])
        rotations[hidden, :, 1:] *= -1.0
        facing[hidden, 1:] *= -1.0
    return positions, rotations, facing


def write_loader_clip(name, sparse, frames, counterfactual=False):
    positions, rotations, facing = loader_clip(sparse, frames, counterfactual)
    local = inverse_tpos_rebase(Quaternions(rotations), CHAIN)
    np.savez(
        ASSET / 'motions' / f'Sheep-{name}.npz',
        global_positions=positions,
        local_rotations=local,
        root_facing_quat=facing,
        fps=FPS,
    )


def aligned_quaternions(qs):
    result = qs.copy()
    for index in range(1, len(result)):
        signs = np.where(np.sum(result[index - 1] * result[index], axis=-1) < 0, -1.0, 1.0)
        result[index] *= signs[:, None] if signs.ndim else signs
    return result


def piecewise_control(sparse, frames, smooth=False):
    query = np.arange(60, dtype=np.float64)
    phase = np.empty(60, dtype=np.float64)
    segment = np.zeros(60, dtype=np.int32)
    for frame in range(60):
        s = max(0, min(len(frames) - 2, np.searchsorted(frames, frame, side='right') - 1))
        segment[frame] = s
        phase[frame] = (frame - frames[s]) / (frames[s + 1] - frames[s])
    if smooth:
        phase = phase * phase * (3.0 - 2.0 * phase)
    rotations = np.empty((60, sparse['rotations'].qs.shape[1], 4))
    for joint in range(rotations.shape[1]):
        qs = aligned_quaternions(sparse['rotations'].qs[:, joint])
        for s in range(len(frames) - 1):
            selected = segment == s
            slerp = Slerp([0.0, 1.0], quat_rotation(qs[s:s + 2]))
            rotations[selected, joint] = wxyz(slerp(phase[selected]))
    facing_qs = aligned_quaternions(sparse['facing'].qs)
    facing = np.empty((60, 4))
    root = np.empty((60, 3))
    for s in range(len(frames) - 1):
        selected = segment == s
        facing[selected] = wxyz(Slerp([0.0, 1.0], quat_rotation(facing_qs[s:s + 2]))(phase[selected]))
        u = phase[selected, None]
        root[selected] = (1.0 - u) * sparse['positions'][s, 0] + u * sparse['positions'][s + 1, 0]
    rotations = Quaternions(rotations)
    positions = fk_global_positions(rotations, CHAIN['parents'], CHAIN['tpos_offsets'], root)
    return {'positions': positions, 'rotations': rotations, 'facing': Quaternions(facing)}


(ASSET / 'motions').mkdir(parents=True, exist_ok=True)
for name in ('cond.npy', 'Sheep.glb', 'invariants.json'):
    shutil.copy2(RIG_SOURCE / name, ASSET / name)
CHAIN = np.load(ASSET / 'cond.npy', allow_pickle=True).item()['Sheep']
summary = json.loads((RIG_SOURCE / 'summary.json').read_text())
summary.update({
    'cond': str(ASSET / 'cond.npy'),
    'canonical_glb': str(ASSET / 'Sheep.glb'),
    'n_clips': 5,
    'notes': ['Static repaired SheepChain only. Loader clips are sparse-derived placeholders, not ground-truth motions.'],
})
(ASSET / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

motion = np.load(FINISH_SOURCE).astype(np.float64)
anim = recover_unimate_anim_from_rot(motion, CHAIN['parents'], CHAIN['tpos_offsets'])
root = anim.positions[:, 0].copy()
reference = {
    'positions': fk_global_positions(anim.rotations, CHAIN['parents'], CHAIN['tpos_offsets'], root),
    'rotations': Quaternions(anim.rotations.qs.copy()),
    'facing': Quaternions(anim.orients.qs.copy()),
}
assert reference['positions'].shape[0] == 60
(RUN / 'references').mkdir(exist_ok=True)
(RUN / 'controls').mkdir(exist_ok=True)
np.save(RUN / 'references/finish42_evaluation_only.npy', features_from_poses(reference, True))

provenance = {
    'reference_type': 'User-accepted repaired Sheep finish 42: synthetic UniMate result with external root trajectory and pose finishing; not measured ground truth.',
    'reference_source_path': str(FINISH_SOURCE),
    'reference_source_sha256': sha256(FINISH_SOURCE),
    'static_rig_source': str(RIG_SOURCE),
    'static_cond_sha256': sha256(ASSET / 'cond.npy'),
    'static_glb_sha256': sha256(ASSET / 'Sheep.glb'),
    'prompt': PROMPT,
    'feature_frames': 60,
    'fps': FPS,
    'apex_frame': 28,
    'apex_root_y_unimate_z_blender': float(reference['positions'][28, 0, 1]),
    'velocity_policy': 'All observed physical velocity channels are zero for every model group. Nonobserved x1 slots are zero.',
    'loader_policy': 'The loader receives sparse-derived placeholder clips. The wrapper discards loader x1/GT and reconstructs observations solely from each independent sparse feature file.',
    'forbidden_inputs': ['original broken-rig UniMate outputs', 'old graze', 'full reference as model condition', 'reference ground alignment', 'hidden root trajectory', 'hidden velocity'],
    'groups': {},
}
for group, frames in GROUPS.items():
    sparse = subset(reference, frames)
    features = features_from_poses(sparse, False)
    np.savez(
        RUN / f'references/sparse_{group}.npz',
        global_positions=sparse['positions'],
        local_rotations=sparse['rotations'].qs,
        root_facing_quat=sparse['facing'].qs,
        feature_frames=np.array(frames),
        source_sha256=sha256(FINISH_SOURCE),
    )
    np.save(RUN / f'references/observed_features_{group}.npy', features)
    write_loader_clip(group, sparse, frames)
    write_loader_clip(f'{group}_cf', sparse, frames, counterfactual=True)
    for name in (group, f'{group}_cf'):
        spec = [{'asset': str(ASSET), 'id': name, 'clip': name, 'prompt': PROMPT}]
        (RUN / f'inputs/{name}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    provenance['groups'][group] = {
        'observed_frames': frames,
        'sparse_package': str(RUN / f'references/sparse_{group}.npz'),
        'sparse_package_sha256': sha256(RUN / f'references/sparse_{group}.npz'),
        'root_start_xyz': sparse['positions'][0, 0].tolist(),
        'root_end_xyz': sparse['positions'][-1, 0].tolist(),
        'observed_root_y': sparse['positions'][:, 0, 1].tolist(),
        'root_xz_constraint': 'Net displacement between frames 0 and 59 only; identical formula for all model groups.',
        'extra_anchors': group == 'd',
    }

b_sparse = subset(reference, GROUPS['b'])
for tag, smooth in (('c_slerp', False), ('c_smooth', True)):
    control = piecewise_control(b_sparse, GROUPS['b'], smooth=smooth)
    np.save(RUN / f'controls/{tag}.npy', features_from_poses(control, True))
(RUN / 'reference_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(json.dumps(provenance, indent=2))
