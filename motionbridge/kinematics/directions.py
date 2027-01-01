"""Direction-driven minimal-arc Swing rotation solver for arbitrary skeletons and rest frames."""

from __future__ import annotations

from typing import Optional

import numpy as np

from motionbridge.geometry.rotations import (
    align_vectors,
    make_quat_hemisphere_continuous,
    mat_to_quat,
    quat_to_mat,
)
from motionbridge.kinematics.fk import compute_rest_global_rotations
from motionbridge.schema.rig import SkeletonSpec


def solve_direction_swing_rotations(
    edge_directions: np.ndarray,
    edge_valid: np.ndarray,
    edge_parents: np.ndarray,
    edge_children: np.ndarray,
    skeleton: SkeletonSpec,
    *,
    base_local_rotations: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local rotations aligning skeleton edges (parent -> child) to observed world directions.

    General mathematical relation for ANY rest_local_rotations and ANY joint order:
        v_rest_world(p -> c) = R_rest_global[p] @ rest_offsets[c]
        W_world = align_vectors(v_rest_world, observed_direction)
        R_global_target[p] = W_world @ R_rest_global[p]
        R_local[j] = R_global[parent(j)].T @ R_global[j]

    Un-overridden descendants of overridden joints preserve their base local rotation
    relative to their parent.

    Crucially: minimal-arc Swing alignment CANNOT observe axial twist around the bone axis,
    so `twist_observable` is returned as all False for direction-derived rotations.

    Returns:
        (local_rotations [T, J, 4] wxyz, derived_joint_mask [T, J] bool, twist_observable [T, J] bool).
    """
    dirs = np.asarray(edge_directions, dtype=np.float64)
    valid = np.asarray(edge_valid, dtype=bool)
    ep = np.asarray(edge_parents, dtype=np.int32)
    ec = np.asarray(edge_children, dtype=np.int32)

    T, E = dirs.shape[:2]
    J = skeleton.num_joints
    topo = skeleton.topological_order()
    topo_rank = {j: r for r, j in enumerate(topo)}
    parents = skeleton.parents
    offsets = skeleton.rest_offsets
    R_rest_g = compute_rest_global_rotations(skeleton)

    if base_local_rotations is None:
        base_q = np.tile(skeleton.rest_local_rotations[None], (T, 1, 1))
    else:
        bq = np.asarray(base_local_rotations, dtype=np.float64)
        base_q = np.tile(bq[None], (T, 1, 1)) if bq.ndim == 2 else bq.copy()

    R_base_local = quat_to_mat(base_q)  # [T, J, 3, 3]
    # Compute base global rotations in topological order
    R_g = np.empty((T, J, 3, 3), dtype=np.float64)
    for j in topo:
        p = int(parents[j])
        if p < 0:
            R_g[:, j] = R_base_local[:, j]
        else:
            R_g[:, j] = np.matmul(R_g[:, p], R_base_local[:, j])

    # Sort edges topologically by parent joint
    edge_order = sorted(range(E), key=lambda e: topo_rank[int(ep[e])])
    derived_mask = np.zeros((T, J), dtype=bool)
    twist_obs = np.zeros((T, J), dtype=bool)

    for e in edge_order:
        p_j = int(ep[e])
        c_j = int(ec[e])
        v_rest_world = R_rest_g[p_j] @ offsets[c_j]
        if float(np.linalg.norm(v_rest_world)) < 1e-8:
            continue
        for t in range(T):
            if valid[t, e] and np.all(np.isfinite(dirs[t, e])) and float(np.linalg.norm(dirs[t, e])) > 1e-8:
                W_world = align_vectors(v_rest_world, dirs[t, e])
                R_g[t, p_j] = W_world @ R_rest_g[p_j]
                derived_mask[t, p_j] = True

    # Propagate overridden parent rotations through the entire descendant subtree keeping base local rotations
    propagated_mask = derived_mask.copy()
    for j in topo:
        p = int(parents[j])
        if p < 0:
            continue
        for t in range(T):
            if not derived_mask[t, j] and propagated_mask[t, p]:
                R_g[t, j] = R_g[t, p] @ R_base_local[t, j]
                propagated_mask[t, j] = True

    # Convert global rotations -> local rotations in topological order
    R_local = np.empty_like(R_g)
    for j in topo:
        p = int(parents[j])
        if p < 0:
            R_local[:, j] = R_g[:, j]
        else:
            R_local[:, j] = np.matmul(np.swapaxes(R_g[:, p], -1, -2), R_g[:, j])

    local_q = make_quat_hemisphere_continuous(mat_to_quat(R_local))
    return local_q, derived_mask, twist_obs
