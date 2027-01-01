"""Kinematics package: general-topology FK, direction Swing solver, IK, and zero-leakage interpolation."""

from motionbridge.kinematics.directions import solve_direction_swing_rotations
from motionbridge.kinematics.fk import (
    check_bone_lengths,
    compute_rest_global_rotations,
    forward_kinematics,
    local_to_world_rest_delta,
    world_rest_delta_to_local,
)
from motionbridge.kinematics.ik import (
    build_reference_pose,
    solve_position_only_ik,
)
from motionbridge.kinematics.interpolation import (
    interpolate_poses_pchip,
    interpolate_poses_slerp,
    kinematic_refine_r5,
    select_sparse_keyframes,
)

__all__ = [
    "compute_rest_global_rotations",
    "forward_kinematics",
    "local_to_world_rest_delta",
    "world_rest_delta_to_local",
    "check_bone_lengths",
    "solve_direction_swing_rotations",
    "build_reference_pose",
    "solve_position_only_ik",
    "select_sparse_keyframes",
    "interpolate_poses_slerp",
    "interpolate_poses_pchip",
    "kinematic_refine_r5",
]
