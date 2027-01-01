"""Geometry package: coordinates, SO(3)/quaternion rotations, and timebase resampling."""

from motionbridge.geometry.coordinates import (
    CANONICAL_FRAME,
    frame_basis_transform,
    transform_points,
    transform_rotations,
    transform_vectors,
)
from motionbridge.geometry.rotations import (
    align_vectors,
    make_quat_hemisphere_continuous,
    mat_geodesic_deg,
    mat_to_quat,
    mat_to_rot6d_cols,
    quat_geodesic_deg,
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_to_mat,
    rot6d_cols_to_mat,
    swing_twist_decompose,
    unit,
)
from motionbridge.geometry.timebase import (
    build_target_timeline,
    resample_directions,
    resample_positions,
    resample_quaternions,
)

__all__ = [
    "CANONICAL_FRAME",
    "frame_basis_transform",
    "transform_points",
    "transform_vectors",
    "transform_rotations",
    "unit",
    "align_vectors",
    "quat_normalize",
    "quat_to_mat",
    "mat_to_quat",
    "quat_mul",
    "quat_inv",
    "make_quat_hemisphere_continuous",
    "quat_geodesic_deg",
    "mat_geodesic_deg",
    "swing_twist_decompose",
    "mat_to_rot6d_cols",
    "rot6d_cols_to_mat",
    "build_target_timeline",
    "resample_directions",
    "resample_quaternions",
    "resample_positions",
]
