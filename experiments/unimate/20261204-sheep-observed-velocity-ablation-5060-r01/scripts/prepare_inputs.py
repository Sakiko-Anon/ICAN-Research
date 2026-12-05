import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from Quaternions import Quaternions
from unimate.utils.motion_utils import compute_cont6d_params, compute_rifke

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
PREVIOUS = PROJECT / 'experiments/unimate/20261204-sheep-natural-jump-5060-r01'
ASSET = RUN / 'inputs/SheepChain'
SPARSE_PATH = RUN / 'references/sparse_d.npz'
FRAMES = np.array([0, 19, 28, 39, 59], dtype=np.int64)
FPS = 30
PROMPT = 'A sheep jumps up.'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quat_rotation(qs):
    return Rotation.from_quat(np.roll(qs, -1, axis=-1))


def aligned(qs):
    result = qs.copy()
    for index in range(1, len(result)):
        if np.sum(result[index - 1] * result[index]) < 0:
            result[index] *= -1
    return result


def features_without_velocity(sparse):
    positions = sparse['global_positions']
    rotations = Quaternions(sparse['local_rotations'])
    facing = Quaternions(sparse['root_facing_quat'])
    chain = np.load(ASSET / 'cond.npy', allow_pickle=True).item()['Sheep']
    rifke = compute_rifke(positions, facing)
    cont = compute_cont6d_params(positions, rotations, chain['parents'], facing)[0]
    return np.concatenate([rifke, cont, np.zeros_like(positions)], axis=-1)


def estimate_velocities(sparse):
    positions = sparse['global_positions'].astype(np.float64)
    facing = aligned(sparse['root_facing_quat'].astype(np.float64))
    interpolator = PchipInterpolator(FRAMES, positions, axis=0, extrapolate=False)
    local = np.zeros_like(positions)
    world = np.zeros_like(positions)
    destination_facing = facing.copy()
    for row, frame in enumerate(FRAMES):
        if frame in (0, 59):
            continue
        segment = int(np.searchsorted(FRAMES, frame, side='right') - 1)
        pair = facing[segment:segment + 2]
        if np.sum(pair[0] * pair[1]) < 0:
            pair[1] *= -1
        destination_facing[row] = np.roll(Slerp(
            [FRAMES[segment], FRAMES[segment + 1]], quat_rotation(pair)
        )([frame + 1]).as_quat()[0], 1)
        world[row] = interpolator([frame, frame + 1])[1] - positions[row]
        repeated = np.repeat(destination_facing[row:row + 1], positions.shape[1], axis=0)
        local[row] = Quaternions(repeated) * world[row]
    local[[0, -1]] = 0
    world[[0, -1]] = 0
    return local, world, destination_facing


(RUN / 'references').mkdir(parents=True, exist_ok=True)
(ASSET / 'motions').mkdir(parents=True, exist_ok=True)
for name in ('cond.npy', 'Sheep.glb', 'invariants.json', 'summary.json'):
    source = PREVIOUS / 'inputs/SheepChain' / name
    if not (ASSET / name).exists():
        shutil.copy2(source, ASSET / name)
summary = json.loads((ASSET / 'summary.json').read_text())
summary.update({
    'n_clips': 4,
    'cond': str(ASSET / 'cond.npy'),
    'canonical_glb': str(ASSET / 'Sheep.glb'),
    'notes': ['Static repaired SheepChain only. Z/E loader clips are identical sparse-derived placeholders, not ground-truth motions.'],
})
(ASSET / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
for name in ('sparse_d.npz', 'finish42_evaluation_only.npy'):
    source = PREVIOUS / 'references' / name
    if not (RUN / 'references' / name).exists():
        shutil.copy2(source, RUN / 'references' / name)

with np.load(SPARSE_PATH) as data:
    assert np.array_equal(data['feature_frames'], FRAMES)
    sparse = {key: data[key].copy() for key in (
        'global_positions', 'local_rotations', 'root_facing_quat')}
assert sparse['global_positions'].shape[0] == 5
base = features_without_velocity(sparse)
previous_base = np.load(PREVIOUS / 'references/observed_features_d.npy')
assert np.array_equal(base, previous_base), 'Zero-velocity base differs from previous D features'
local, world, destination_facing = estimate_velocities(sparse)
estimated = base.copy()
estimated[:, :, 9:12] = local
np.save(RUN / 'references/observed_features_z.npy', base)
np.save(RUN / 'references/observed_features_e.npy', estimated)
np.savez_compressed(
    RUN / 'references/estimated_observed_velocities.npz',
    feature_frames=FRAMES,
    local_velocity=local,
    world_displacement=world,
    destination_facing_quat=destination_facing,
    sparse_package_sha256=sha256(SPARSE_PATH),
)

for group in ('z', 'e'):
    for suffix, source_name in (('', 'd'), ('_cf', 'd_cf')):
        name = group + suffix
        shutil.copy2(
            PREVIOUS / f'inputs/SheepChain/motions/Sheep-{source_name}.npz',
            ASSET / 'motions' / f'Sheep-{name}.npz',
        )
        spec = [{'asset': str(ASSET), 'id': name, 'clip': name, 'prompt': PROMPT}]
        (RUN / f'inputs/{name}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')

chain = np.load(ASSET / 'cond.npy', allow_pickle=True).item()['Sheep']
previous_provenance = json.loads((PREVIOUS / 'reference_provenance.json').read_text())
provenance = {
    'experiment': 'Single-variable observed physical velocity ablation on previous five-pose D sampling path.',
    'previous_run': str(PREVIOUS),
    'previous_sparse_sha256': sha256(PREVIOUS / 'references/sparse_d.npz'),
    'reference_type': previous_provenance['reference_type'],
    'reference_source_path': previous_provenance['reference_source_path'],
    'reference_source_sha256': previous_provenance['reference_source_sha256'],
    'reference_use': 'Evaluation and rendering only. The estimator reads only sparse_d.npz.',
    'static_cond_sha256': sha256(ASSET / 'cond.npy'),
    'static_glb_sha256': sha256(ASSET / 'Sheep.glb'),
    'prompt': PROMPT,
    'feature_frames': 60,
    'fps': FPS,
    'observed_frames': FRAMES.tolist(),
    'joint_names': list(chain['joint_names']),
    'root_start_xyz': sparse['global_positions'][0, 0].tolist(),
    'root_end_xyz': sparse['global_positions'][-1, 0].tolist(),
    'root_xz_constraint': 'Net displacement between frames 0 and 59 only; identical previous D formula for Z and E.',
    'forbidden_inputs': previous_provenance['forbidden_inputs'],
    'estimator': {
        'name': 'PCHIP forward one-frame displacement with destination-facing SLERP',
        'input': str(SPARSE_PATH),
        'input_sha256': sha256(SPARSE_PATH),
        'known_frames': FRAMES.tolist(),
        'position_interpolation': 'scipy.interpolate.PchipInterpolator per global joint XYZ, axis=time, extrapolate=False',
        'velocity_frames_estimated': [19, 28, 39],
        'forced_zero_frames': [0, 59],
        'formula': 'v_local[t] = facing_slerp(t+1) * (PCHIP(t+1)-PCHIP(t)); v_local[0]=v_local[59]=0',
        'time_scale': 'One-frame displacement; no multiplication or division by fps',
        'facing': 'Piecewise quaternion SLERP between the two adjacent known frames, sign-aligned',
        'unknown_motion_frames_used': False,
        'post_export_smoothing': False,
    },
    'groups': {
        'z': {
            'observed_frames': FRAMES.tolist(),
            'features': str(RUN / 'references/observed_features_z.npy'),
            'features_sha256': sha256(RUN / 'references/observed_features_z.npy'),
            'velocity_policy': 'All root and joint observed physical velocities are zero.',
        },
        'e': {
            'observed_frames': FRAMES.tolist(),
            'features': str(RUN / 'references/observed_features_e.npy'),
            'features_sha256': sha256(RUN / 'references/observed_features_e.npy'),
            'velocity_policy': 'PCHIP-estimated at 19/28/39; zero at 0/59; nonobserved slots zero.',
        },
    },
}
(RUN / 'reference_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(json.dumps({
    'status': 'PASS',
    'sparse_sha256': sha256(SPARSE_PATH),
    'base_matches_previous_d_bitwise': True,
    'nonzero_rows': {str(int(FRAMES[i])): int(np.count_nonzero(local[i])) for i in range(5)},
    'root_local_velocity': local[:, 0].tolist(),
    'nonroot_max_abs_by_observed_frame': np.abs(local[:, 1:]).max(axis=(1, 2)).tolist(),
}, indent=2))
