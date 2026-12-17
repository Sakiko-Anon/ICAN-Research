
"""Window layout, official feature recovery, and overlap stitching in model space."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from Quaternions import Quaternions
from unimate.utils.motion_utils import (
    compute_unimate_motion_feats,
    fk_global_positions,
    hml_rotations_to_bvh_quaternions,
    recover_unimate_joint_pos_from_ric,
    recover_unimate_root_quat_and_pos,
)


@dataclass
class Pose:
    root: np.ndarray
    local: np.ndarray
    facing: np.ndarray
    fk: np.ndarray
    ric: np.ndarray | None = None


def stabilize(quats):
    result = quats.copy()
    minus = (result[:-1] * result[1:]).sum(axis=-1) < 0
    result[1:] *= np.cumprod(np.where(minus, -1, 1), axis=0)[..., None]
    return result


def slerp(a, b, weight):
    b = np.where((a * b).sum(axis=-1, keepdims=True) < 0, -b, b)
    dot = np.clip((a * b).sum(axis=-1, keepdims=True), 0, 1)
    angle = np.arccos(dot)
    denom = np.sinc(angle / np.pi)
    q = ((1 - weight) * np.sinc((1 - weight) * angle / np.pi) * a
         + weight * np.sinc(weight * angle / np.pi) * b) / denom
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def geo(a, b):
    relative = Rotation.from_quat(a.reshape(-1, 4)[:, [1, 2, 3, 0]]).inv()
    relative *= Rotation.from_quat(b.reshape(-1, 4)[:, [1, 2, 3, 0]])
    return np.degrees(relative.magnitude()).reshape(a.shape[:-1])


def build_pose(root, local, facing, parents, offsets, ric=None):
    local, facing = stabilize(local), stabilize(facing)
    fk = fk_global_positions(Quaternions(local), parents, offsets, root)
    if not all(np.isfinite(x).all() for x in (root, local, facing, fk)):
        raise ValueError("Non-finite pose")
    return Pose(root, local, facing, fk, ric)


def decode(features, parents, offsets, terminal_facing=None, anchor=None):
    # Appended state is a terminal pose, never an additional real feature.
    terminal = features[-1:].copy()
    if terminal_facing is not None:
        terminal[0, 0, 3:9] = terminal_facing
    states = np.concatenate((features, terminal))
    facing, root = recover_unimate_root_quat_and_pos(states[:, 0])
    local = hml_rotations_to_bvh_quaternions(states[..., 3:9], parents)
    ric = recover_unimate_joint_pos_from_ric(states)
    if anchor is not None:
        index, point = anchor
        delta = np.asarray(point) - root[index]
        delta[1] = 0
        root += delta
        ric += delta
    return build_pose(root, local.qs, facing.qs, parents, offsets, ric)


def encode(pose, parents):
    return compute_unimate_motion_feats(
        pose.fk, Quaternions(pose.local), parents, Quaternions(pose.facing)
    )


def aligned_windows(windows, hard, layout, parents, offsets):
    """Use the historical retained entry point to set each XZ integration constant."""
    results = []
    for i, (lo, features) in enumerate(zip(layout.starts, windows)):
        retained = layout.overlap if i else 0
        results.append(decode(features, parents, offsets, anchor=(retained, hard.root[lo + retained])))
    return results


def blend(windows, hard, layout, parents, offsets):
    root, local, facing = hard.root.copy(), hard.local.copy(), hard.facing.copy()
    weights = (1 - np.cos(np.pi * np.arange(layout.overlap) / (layout.overlap - 1))) / 2
    for i, lo in enumerate(layout.starts[1:]):
        a, b = windows[i:i + 2]
        count = layout.overlap
        overlap = slice(lo, lo + count)
        previous = slice(lo - layout.starts[i], lo - layout.starts[i] + count)
        root[overlap] = (1 - weights[:, None]) * a.root[previous] + weights[:, None] * b.root[:count]
        local[overlap] = slerp(a.local[previous], b.local[:count], weights[:, None, None])
        facing[overlap] = slerp(a.facing[previous], b.facing[:count], weights[:, None])
    return build_pose(root, local, facing, parents, offsets)


def mix_history(known, observation, history):
    """Both conditions use normalized coordinates in the same packed J,D,T layout."""
    historical = np.zeros_like(observation)
    proposed = np.zeros_like(known)
    j, d, t = history.shape
    historical[0, :j, :d, :t] = True
    proposed[0, :j, :d, :t] = history
    return np.where(historical & ~observation, proposed, known), historical, historical | observation

