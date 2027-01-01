"""Reference pose builders and position-only analytic IK (strictly ID-based, zero hardcoded indices)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from motionbridge.geometry.rotations import align_vectors, mat_to_quat, quat_to_mat, unit
from motionbridge.kinematics.directions import solve_direction_swing_rotations
from motionbridge.kinematics.fk import compute_rest_global_rotations
from motionbridge.schema.rig import SkeletonSpec


def build_reference_pose(
    skeleton: SkeletonSpec,
    reference_pose_config: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct an explicit reference pose (root_pos [3], local_rotations [J, 4] wxyz).

    By default returns the skeleton's exact rest pose (NOT frame 0!).
    If `reference_pose_config` specifies `edge_directions` (list of `{parent, child, direction}`),
    applies minimal-arc direction alignment to those configured edges — completely free of
    hardcoded joint indices or X-Bot assumptions!
    """
    cfg = reference_pose_config or {}
    root_pos = skeleton.rest_global_positions[skeleton.root_idx].astype(np.float64).copy()
    if "root_position" in cfg and cfg["root_position"] is not None:
        root_pos = np.asarray(cfg["root_position"], dtype=np.float64).copy()

    base_q = skeleton.rest_local_rotations.astype(np.float64).copy()
    edge_specs = cfg.get("edge_directions") or []
    if not edge_specs:
        return root_pos, base_q

    ep, ec, dirs = [], [], []
    for item in edge_specs:
        p_id = str(item["parent"])
        c_id = str(item["child"])
        if not skeleton.has_edge(p_id, c_id):
            continue
        ep.append(skeleton.joint_index(p_id))
        ec.append(skeleton.joint_index(c_id))
        dirs.append(unit(np.asarray(item["direction"], dtype=np.float64)))

    if not ep:
        return root_pos, base_q

    dirs_arr = np.asarray(dirs, dtype=np.float64)[None]  # [1, E, 3]
    valid_arr = np.ones((1, len(ep)), dtype=bool)
    local_q, _, _ = solve_direction_swing_rotations(
        dirs_arr,
        valid_arr,
        np.asarray(ep, dtype=np.int32),
        np.asarray(ec, dtype=np.int32),
        skeleton,
        base_local_rotations=base_q,
    )
    return root_pos, local_q[0]


def solve_position_only_ik(
    obs_positions: np.ndarray,
    pos_obs_mask: np.ndarray,
    skeleton: SkeletonSpec,
    *,
    base_local_rotations: Optional[np.ndarray] = None,
    frame_obs_mask: Optional[np.ndarray] = None,
    triad_specs: Optional[list[dict[str, str]]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-leakage analytic direction-align IK strictly from observed 3D joint positions.

    Works on any SkeletonSpec using `topological_order()`, `rest_offsets`, and `rest_local_rotations`.
    Optional `triad_specs` (list of `{joint, x_pos, x_neg, y_child}` joint IDs) recover full
    3D orientation for multi-child hubs (e.g., pelvis or chest) when observed.
    """
    pos = np.asarray(obs_positions, dtype=np.float64)
    mask = np.asarray(pos_obs_mask, dtype=bool)
    T, J, _ = pos.shape
    topo = skeleton.topological_order()
    parents = skeleton.parents
    offsets = skeleton.rest_offsets
    R_rest_g = compute_rest_global_rotations(skeleton)

    if base_local_rotations is None:
        base_q = np.tile(skeleton.rest_local_rotations[None], (T, 1, 1))
    else:
        bq = np.asarray(base_local_rotations, dtype=np.float64)
        base_q = np.tile(bq[None], (T, 1, 1)) if bq.ndim == 2 else bq.copy()

    R_base_local = quat_to_mat(base_q)
    root_pos = np.tile(skeleton.rest_global_positions[skeleton.root_idx][None], (T, 1))
    local_q = base_q.copy()

    # Pre-resolve triad specs by joint ID
    triads_by_joint: dict[int, tuple[int, int, int]] = {}
    for spec in (triad_specs or []):
        if all(skeleton.has_joint(spec[k]) for k in ("joint", "x_pos", "x_neg", "y_child")):
            triads_by_joint[skeleton.joint_index(spec["joint"])] = (
                skeleton.joint_index(spec["x_pos"]),
                skeleton.joint_index(spec["x_neg"]),
                skeleton.joint_index(spec["y_child"]),
            )

    # Precompute children lists
    children_map = {j: skeleton.children_of(j) for j in range(J)}

    for t in range(T):
        if frame_obs_mask is not None and not bool(frame_obs_mask[t]):
            continue
        pt = pos[t]
        mt = mask[t]
        if mt[skeleton.root_idx] and np.all(np.isfinite(pt[skeleton.root_idx])):
            root_pos[t] = pt[skeleton.root_idx]

        Rg = np.empty((J, 3, 3), dtype=np.float64)
        for j in topo:
            p = int(parents[j])
            Rg[j] = R_base_local[t, j] if p < 0 else (Rg[p] @ R_base_local[t, j])

        for j in topo:
            # 1) Multi-child triad orientation if configured and observed
            if j in triads_by_joint:
                xp, xn, yc = triads_by_joint[j]
                if mt[j] and mt[xp] and mt[xn] and mt[yc]:
                    xr = unit(skeleton.rest_global_positions[xp] - skeleton.rest_global_positions[xn])
                    yr = unit(skeleton.rest_global_positions[yc] - skeleton.rest_global_positions[j])
                    yr_p = yr - float(np.dot(yr, xr)) * xr
                    xo = unit(pt[xp] - pt[xn])
                    yo = unit(pt[yc] - pt[j])
                    yo_p = yo - float(np.dot(yo, xo)) * xo
                    if float(np.linalg.norm(yr_p)) > 1e-6 and float(np.linalg.norm(yo_p)) > 1e-6:
                        yr = unit(yr_p)
                        zr = unit(np.cross(xr, yr))
                        yo = unit(yo_p)
                        zo = unit(np.cross(xo, yo))
                        R_r = np.stack([xr, yr, zr], axis=1)
                        R_o = np.stack([xo, yo, zo], axis=1)
                        Rg[j] = (R_o @ R_r.T) @ R_rest_g[j]
                        continue

            # 2) Direct parent->child bone alignment if a primary child is observed
            if mt[j]:
                obs_children = [
                    c for c in children_map[j]
                    if mt[c] and float(np.linalg.norm(offsets[c])) > 1e-6
                ]
                if len(obs_children) == 1:
                    c = obs_children[0]
                    v_obs = pt[c] - pt[j]
                    if float(np.linalg.norm(v_obs)) > 1e-6:
                        v_rest_w = R_rest_g[j] @ offsets[c]
                        Rg[j] = align_vectors(v_rest_w, v_obs) @ R_rest_g[j]
                        continue
            # Otherwise inherit from parent with base local rotation
            p = int(parents[j])
            if p >= 0:
                Rg[j] = Rg[p] @ R_base_local[t, j]

        # Convert global -> local
        Rl = np.empty_like(Rg)
        for j in topo:
            p = int(parents[j])
            Rl[j] = Rg[j] if p < 0 else (Rg[p].T @ Rg[j])
        local_q[t] = mat_to_quat(Rl)

    return root_pos, local_q
