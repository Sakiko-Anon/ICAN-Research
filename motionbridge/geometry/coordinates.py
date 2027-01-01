"""Coordinate frame conventions and deterministic basis transformations."""

from __future__ import annotations

import numpy as np

from motionbridge.schema.rig import FrameSpec

CANONICAL_FRAME = FrameSpec(
    handedness="right",
    up="+Y",
    forward="+Z",
    length_unit="BU",
    scale=1.0,
    quat_order="wxyz",
    rest_convention="identity_world_aligned",
)

_AXIS_VEC: dict[str, np.ndarray] = {
    "+X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-X": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "+Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-Z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
}


def _frame_basis_columns(frame: FrameSpec) -> np.ndarray:
    """Return 3x3 matrix whose columns are (right/+X_canon, up/+Y_canon, forward/+Z_canon) expressed in `frame`."""
    if frame.up not in _AXIS_VEC or frame.forward not in _AXIS_VEC:
        raise ValueError(f"Unsupported axis spec: up={frame.up!r}, forward={frame.forward!r}")
    up = _AXIS_VEC[frame.up]
    fwd = _AXIS_VEC[frame.forward]
    if abs(float(np.dot(up, fwd))) > 1e-6:
        raise ValueError(f"up ({frame.up}) and forward ({frame.forward}) must be orthogonal")
    if frame.handedness == "right":
        # Canonical right-handed: X = Y x Z (so X x Y = Z)
        right = np.cross(up, fwd)
    elif frame.handedness == "left":
        right = np.cross(fwd, up)
    else:
        raise ValueError(f"Invalid handedness: {frame.handedness!r}")
    return np.stack([right, up, fwd], axis=1)


def frame_basis_transform(src: FrameSpec, dst: FrameSpec) -> np.ndarray:
    """Return 3x3 orthogonal matrix T such that v_dst = v_src @ T.T (column-vector: v_dst = T @ v_src)."""
    B_src = _frame_basis_columns(src)
    B_dst = _frame_basis_columns(dst)
    # A vector with semantic coords c has v_src = B_src @ c, v_dst = B_dst @ c => v_dst = (B_dst @ B_src.T) @ v_src
    return B_dst @ B_src.T


def transform_vectors(vectors: np.ndarray, src: FrameSpec, dst: FrameSpec) -> np.ndarray:
    """Transform unit/direction vectors from `src` coordinate frame to `dst` coordinate frame."""
    T = frame_basis_transform(src, dst)
    arr = np.asarray(vectors, dtype=np.float64)
    return np.einsum("ij,...j->...i", T, arr)


def transform_points(
    points: np.ndarray,
    src: FrameSpec,
    dst: FrameSpec,
    *,
    allow_uncalibrated_scale: bool = False,
) -> np.ndarray:
    """Transform 3D positions from `src` to `dst`, applying fixed unit scale when declared."""
    if (
        src.length_unit != dst.length_unit
        and ("uncalibrated" in src.length_unit or "uncalibrated" in dst.length_unit)
        and not allow_uncalibrated_scale
    ):
        raise ValueError(
            f"Refusing to convert positions between '{src.length_unit}' and '{dst.length_unit}' "
            "without explicit calibration scale."
        )
    scale_ratio = float(src.scale) / max(float(dst.scale), 1e-12)
    T = frame_basis_transform(src, dst)
    arr = np.asarray(points, dtype=np.float64) * scale_ratio
    return np.einsum("ij,...j->...i", T, arr)


def transform_rotations(rot_mats: np.ndarray, src: FrameSpec, dst: FrameSpec) -> np.ndarray:
    """Conjugate SO(3) matrices from `src` frame into `dst` frame: R_dst = T @ R_src @ T.T."""
    T = frame_basis_transform(src, dst)
    arr = np.asarray(rot_mats, dtype=np.float64)
    return np.einsum("ij,...jk,lk->...il", T, arr, T)
