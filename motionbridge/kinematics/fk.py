"""General-topology Forward Kinematics supporting arbitrary joint ordering and non-identity rest rotations."""

from __future__ import annotations

import numpy as np

from motionbridge.geometry.rotations import mat_to_quat, quat_to_mat
from motionbridge.schema.rig import SkeletonSpec


def compute_rest_global_rotations(skeleton: SkeletonSpec) -> np.ndarray:
    """Compute rest global rotation matrices [J, 3, 3] respecting topological order and rest_local_rotations."""
    J = skeleton.num_joints
    R_local_rest = quat_to_mat(skeleton.rest_local_rotations)
    R_global_rest = np.empty((J, 3, 3), dtype=np.float64)
    for j in skeleton.topological_order():
        p = int(skeleton.parents[j])
        if p < 0:
            R_global_rest[j] = R_local_rest[j]
        else:
            R_global_rest[j] = R_global_rest[p] @ R_local_rest[j]
    return R_global_rest


def forward_kinematics(
    local_rotations: np.ndarray,
    root_positions: np.ndarray,
    skeleton: SkeletonSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact fixed-bone-length Forward Kinematics on an arbitrary SkeletonSpec.

    Works for:
      - Arbitrary joint ordering (traverses `skeleton.topological_order()`, does NOT assume BFS).
      - Arbitrary `root_idx` (does NOT assume root == 0).
      - Arbitrary `rest_local_rotations` (when `local_rotations == skeleton.rest_local_rotations`
        and `root_positions == skeleton.rest_global_positions[root_idx]`, recovers `rest_global_positions`).

    Args:
        local_rotations: [T, J, 4] wxyz local rotations (in parent local frame).
        root_positions: [T, 3] root joint global positions.
        skeleton: target SkeletonSpec.

    Returns:
        (global_positions [T, J, 3], global_rotations [T, J, 3, 3]).
    """
    loc_q = np.asarray(local_rotations, dtype=np.float64)
    rpos = np.asarray(root_positions, dtype=np.float64)
    T, J = loc_q.shape[:2]
    if J != skeleton.num_joints:
        raise ValueError(f"local_rotations joint count {J} != skeleton.num_joints {skeleton.num_joints}")
    if rpos.shape != (T, 3):
        raise ValueError(f"root_positions shape {rpos.shape} != ({T}, 3)")

    R_local = quat_to_mat(loc_q)  # [T, J, 3, 3]
    gpos = np.empty((T, J, 3), dtype=np.float64)
    grot = np.empty((T, J, 3, 3), dtype=np.float64)
    offsets = skeleton.rest_offsets
    parents = skeleton.parents

    for j in skeleton.topological_order():
        p = int(parents[j])
        if p < 0:
            grot[:, j] = R_local[:, j]
            gpos[:, j] = rpos
        else:
            grot[:, j] = np.matmul(grot[:, p], R_local[:, j])
            gpos[:, j] = gpos[:, p] + np.einsum("tij,j->ti", grot[:, p], offsets[j])
    return gpos, grot


def local_to_world_rest_delta(local_rotations: np.ndarray, skeleton: SkeletonSpec) -> np.ndarray:
    """Convert local rotations [T, J, 4] (wxyz) to world rest-delta SO(3) W[t, j] = R_global @ R_rest_global.T."""
    T = local_rotations.shape[0]
    root_dummy = np.zeros((T, 3), dtype=np.float64)
    _, grot = forward_kinematics(local_rotations, root_dummy, skeleton)
    R_rest_g = compute_rest_global_rotations(skeleton)
    return np.matmul(grot, np.swapaxes(R_rest_g, -1, -2)[None])


def world_rest_delta_to_local(W_global: np.ndarray, skeleton: SkeletonSpec) -> np.ndarray:
    """Convert world rest-delta SO(3) W[T, J, 3, 3] back to local rotations [T, J, 4] (wxyz)."""
    W = np.asarray(W_global, dtype=np.float64)
    T, J = W.shape[:2]
    R_rest_g = compute_rest_global_rotations(skeleton)
    R_global = np.matmul(W, R_rest_g[None])
    R_local = np.empty_like(R_global)
    parents = skeleton.parents
    for j in skeleton.topological_order():
        p = int(parents[j])
        if p < 0:
            R_local[:, j] = R_global[:, j]
        else:
            R_local[:, j] = np.matmul(np.swapaxes(R_global[:, p], -1, -2), R_global[:, j])
    return mat_to_quat(R_local)


def check_bone_lengths(global_positions: np.ndarray, skeleton: SkeletonSpec) -> dict[str, float]:
    """Audit bone lengths across all frames and non-root joints against `skeleton.rest_offsets`."""
    pos = np.asarray(global_positions, dtype=np.float64)
    parents = skeleton.parents
    non_root = [j for j in range(skeleton.num_joints) if int(parents[j]) >= 0]
    if not non_root:
        return {"max_abs_err": 0.0, "rms_err": 0.0, "num_bones": 0}
    rest_lens = np.linalg.norm(skeleton.rest_offsets[non_root], axis=-1)
    pred_lens = np.linalg.norm(pos[:, non_root] - pos[:, parents[non_root]], axis=-1)
    diffs = np.abs(pred_lens - rest_lens[None])
    return {
        "max_abs_err": float(np.max(diffs)),
        "rms_err": float(np.sqrt(np.mean(diffs ** 2))),
        "num_bones": len(non_root),
    }
