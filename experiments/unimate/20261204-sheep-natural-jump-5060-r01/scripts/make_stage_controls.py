import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from Quaternions import Quaternions
from unimate.utils.motion_utils import compute_cont6d_params, compute_local_velocity, compute_rifke, fk_global_positions

RUN = Path(__file__).resolve().parents[1]
CHAIN = np.load(RUN / 'inputs/SheepChain/cond.npy', allow_pickle=True).item()['Sheep']
SPARSE_PATH = RUN / 'references/sparse_d.npz'
SPARSE = np.load(SPARSE_PATH)
FRAMES = SPARSE['feature_frames'].tolist()
ROOTS = SPARSE['global_positions'][:, 0]
ROTATIONS = SPARSE['local_rotations']
FACING = SPARSE['root_facing_quat']


def qr(qs):
    return Rotation.from_quat(np.roll(qs, -1, axis=-1))


def wxyz(rotation):
    return np.roll(rotation.as_quat(), 1, axis=-1)


def align(qs):
    result = qs.copy()
    for index in range(1, len(result)):
        if np.dot(result[index - 1], result[index]) < 0:
            result[index] *= -1.0
    return result


def build(smooth):
    roots = np.empty((60, 3))
    rotations = np.empty((60, ROTATIONS.shape[1], 4))
    facing = np.empty((60, 4))
    aligned_facing = align(FACING)
    for segment in range(len(FRAMES) - 1):
        start, end = FRAMES[segment:segment + 2]
        indices = np.arange(start, end + 1)
        u = ((indices - start) / (end - start)).astype(np.float64)
        if smooth:
            u = u * u * (3.0 - 2.0 * u)
        roots[indices] = (1.0 - u[:, None]) * ROOTS[segment] + u[:, None] * ROOTS[segment + 1]
        facing[indices] = wxyz(Slerp([0.0, 1.0], qr(aligned_facing[segment:segment + 2]))(u))
        for joint in range(ROTATIONS.shape[1]):
            qs = align(ROTATIONS[segment:segment + 2, joint])
            rotations[indices, joint] = wxyz(Slerp([0.0, 1.0], qr(qs))(u))
    rotations = Quaternions(rotations)
    positions = fk_global_positions(rotations, CHAIN['parents'], CHAIN['tpos_offsets'], roots)
    facing = Quaternions(facing)
    rifke = compute_rifke(positions, facing)
    cont = compute_cont6d_params(positions, rotations, CHAIN['parents'], facing)[0]
    velocity = np.zeros((60, positions.shape[1], 3), dtype=np.float64)
    velocity[:-1] = compute_local_velocity(positions, facing)
    return np.concatenate([rifke, cont, velocity], axis=-1)


for tag, smooth in (('d_slerp', False), ('d_smooth', True)):
    features = build(smooth)
    assert features.shape == (60, 24, 12) and np.isfinite(features).all()
    np.save(RUN / f'controls/{tag}.npy', features)
provenance = {
    'source': str(SPARSE_PATH),
    'observed_frames': FRAMES,
    'method': 'Deterministic piecewise joint SLERP plus root translation from five sparse poses only.',
    'd_slerp': 'Linear interpolation within each segment.',
    'd_smooth': 'Independent smoothstep phase within each segment; this is additional smoothing, not a UniMate sample or B result.',
    'no_hidden_reference_or_full_root_trajectory': True,
}
(RUN / 'controls/stage_control_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(json.dumps(provenance, indent=2))
