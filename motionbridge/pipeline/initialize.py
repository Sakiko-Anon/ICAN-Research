"""Zero-leakage MotionInitialPose builder from a MotionCondition."""

from __future__ import annotations

from typing import Optional

import numpy as np

from motionbridge.kinematics.directions import solve_direction_swing_rotations
from motionbridge.kinematics.fk import forward_kinematics
from motionbridge.kinematics.ik import solve_position_only_ik
from motionbridge.kinematics.interpolation import (
    interpolate_poses_pchip,
    interpolate_poses_slerp,
)
from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.result import MotionInitialPose
from motionbridge.schema.validation import validate_condition, validate_initial_pose


def build_initial_pose(
    condition: MotionCondition,
    *,
    method: str = "pchip",
    condition_sha256: Optional[str] = None,
) -> MotionInitialPose:
    """Build a complete, finite kinematic initial pose strictly from masked/allowed entries of `condition`.

    ZERO-LEAKAGE GUARANTEE:
      - Reads ONLY entries where `rot_mask`, `dir_mask`, `pos_mask`, or `root_pos_mask` is True.
      - Never modifies `condition` masks or provenance.
      - Filled unknown DOFs are recorded as `observed_joint_mask=False` so downstream code
        never mistakes filled initial poses for real observations.
    """
    validate_condition(condition)
    skel = condition.skeleton
    T, J = condition.num_frames, condition.num_joints

    # Fallback reference pose stored in condition metadata (or skeleton rest pose)
    ref_root = (
        np.asarray(condition.metadata["reference_root_position"], dtype=np.float64)
        if "reference_root_position" in condition.metadata
        else skel.rest_global_positions[skel.root_idx].astype(np.float64)
    )
    ref_local_q = (
        np.asarray(condition.metadata["reference_local_rotations"], dtype=np.float64)
        if "reference_local_rotations" in condition.metadata
        else skel.rest_local_rotations.astype(np.float64)
    )

    # Assemble strictly allowed per-(t, j) local rotation observations
    src_local_q = np.full((T, J, 4), np.nan, dtype=np.float64)
    obs_joint_mask = np.zeros((T, J), dtype=bool)

    # 1) Start from position-only IK ONLY on masked positions if no rotation/direction covers a joint
    if np.any(condition.pos_mask) and not np.all(condition.rot_mask | ~condition.pos_mask):
        pos_safe = np.where(condition.pos_mask[:, :, None], condition.positions, 0.0)
        frame_has_pos = np.any(condition.pos_mask, axis=1)
        ik_r, ik_q = solve_position_only_ik(
            pos_safe,
            condition.pos_mask,
            skel,
            base_local_rotations=ref_local_q,
            frame_obs_mask=frame_has_pos,
        )
        # Only adopt joints that have at least one observed child position
        for j in range(J):
            children = skel.children_of(j)
            if not children:
                continue
            has_child_obs = condition.pos_mask[:, j] & np.any(condition.pos_mask[:, children], axis=1)
            src_local_q[has_child_obs, j] = ik_q[has_child_obs, j]
            obs_joint_mask[has_child_obs, j] = True
    else:
        ik_r = None

    # 2) Direction-only Swing IK strictly on `dir_mask`
    if condition.num_edges > 0 and np.any(condition.dir_mask):
        dir_safe = np.where(condition.dir_mask[:, :, None], condition.bone_directions, 0.0)
        dir_q, dir_j_valid, _ = solve_direction_swing_rotations(
            dir_safe,
            condition.dir_mask,
            condition.edge_parents,
            condition.edge_children,
            skel,
            base_local_rotations=ref_local_q,
        )
        src_local_q[dir_j_valid] = dir_q[dir_j_valid]
        obs_joint_mask |= dir_j_valid

    # 3) Explicit `rot_mask` entries take highest priority
    if np.any(condition.rot_mask):
        src_local_q[condition.rot_mask] = condition.local_rotations[condition.rot_mask]
        obs_joint_mask |= condition.rot_mask

    # Assemble strictly allowed root positions
    src_root = np.full((T, 3), np.nan, dtype=np.float64)
    obs_root_mask = condition.root_pos_mask.copy()
    if np.any(obs_root_mask):
        src_root[obs_root_mask] = condition.root_positions[obs_root_mask]
    elif ik_r is not None and np.any(condition.pos_mask[:, skel.root_idx]):
        obs_root_mask = condition.pos_mask[:, skel.root_idx].copy()
        src_root[obs_root_mask] = ik_r[obs_root_mask]

    m = method.lower()
    if m == "direct_ik":
        # Direct IK fills any missing slots by SLERP across valid entries (or ref pose if completely unobserved)
        gpos, local_q, rpos = interpolate_poses_slerp(
            condition.timestamps,
            src_local_q,
            src_root,
            obs_joint_mask,
            obs_root_mask,
            skel,
            fallback_local=ref_local_q,
            fallback_root=ref_root,
        )
    elif m == "slerp":
        gpos, local_q, rpos = interpolate_poses_slerp(
            condition.timestamps,
            src_local_q,
            src_root,
            obs_joint_mask,
            obs_root_mask,
            skel,
            fallback_local=ref_local_q,
            fallback_root=ref_root,
        )
    elif m == "pchip":
        gpos, local_q, rpos = interpolate_poses_pchip(
            condition.timestamps,
            src_local_q,
            src_root,
            obs_joint_mask,
            obs_root_mask,
            skel,
            fallback_local=ref_local_q,
            fallback_root=ref_root,
        )
    else:
        raise ValueError(f"Unsupported initial pose method: {method!r} (expected direct_ik | slerp | pchip)")

    init = MotionInitialPose(
        timestamps=condition.timestamps.copy(),
        fps=condition.fps,
        source_frame_ids=condition.source_frame_ids.copy(),
        skeleton=skel,
        local_rotations=local_q,
        root_positions=rpos,
        global_positions_fk=gpos,
        method=m,
        observed_joint_mask=obs_joint_mask,
        observed_root_mask=obs_root_mask,
        condition_ref={
            "condition_sha256": condition_sha256 or "",
            "mapping_id": condition.mapping_ref.get("mapping_id", ""),
            "mode": condition.policy.get("mode", ""),
        },
        metadata={
            "observed_joint_fraction": round(float(obs_joint_mask.mean()), 6),
            "observed_root_fraction": round(float(obs_root_mask.mean()), 6),
        },
    )
    validate_initial_pose(init)
    return init
