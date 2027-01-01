"""Quaternion (wxyz) and SO(3) rotation utilities with near-180 deg stability."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize vector(s) along the last axis safely."""
    arr = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(n, eps)


def quat_normalize(q_wxyz: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    out = np.where(n > eps, arr / np.maximum(n, eps), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    return out


def quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) [..., 4] in wxyz order to SO(3) matrix [..., 3, 3]."""
    q = quat_normalize(q_wxyz)
    shape = q.shape[:-1]
    xyzw = np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1).reshape(-1, 4)
    return Rotation.from_quat(xyzw).as_matrix().reshape(*shape, 3, 3)


def mat_to_quat(R: np.ndarray, *, canonical_hemisphere: bool = False) -> np.ndarray:
    """Convert SO(3) matrix [..., 3, 3] to unit quaternion [..., 4] in wxyz order."""
    R64 = np.asarray(R, dtype=np.float64)
    shape = R64.shape[:-2]
    xyzw = Rotation.from_matrix(R64.reshape(-1, 3, 3)).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, 0:3]], axis=-1)
    if canonical_hemisphere:
        sign = np.where(wxyz[:, 0:1] < 0.0, -1.0, 1.0)
        wxyz = wxyz * sign
    return wxyz.reshape(*shape, 4)


def quat_inv(q_wxyz: np.ndarray) -> np.ndarray:
    q = quat_normalize(q_wxyz)
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quat_mul(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    a = np.asarray(q1_wxyz, dtype=np.float64)
    b = np.asarray(q2_wxyz, dtype=np.float64)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def make_quat_hemisphere_continuous(q_wxyz: np.ndarray) -> np.ndarray:
    """Enforce q[t] . q[t-1] >= 0 along axis 0 for [T, 4] or [T, J, 4] quaternion sequences."""
    out = quat_normalize(q_wxyz).copy()
    if out.ndim == 2:
        for t in range(1, out.shape[0]):
            if float(np.dot(out[t], out[t - 1])) < 0.0:
                out[t] = -out[t]
        return out
    if out.ndim == 3:
        for j in range(out.shape[1]):
            for t in range(1, out.shape[0]):
                if float(np.dot(out[t, j], out[t - 1, j])) < 0.0:
                    out[t, j] = -out[t, j]
        return out
    raise ValueError(f"Expected 2D or 3D quaternion array, got shape {out.shape}")


def align_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal-arc SO(3) matrix rotating unit vector `a` onto `b` (zero axial twist).

    Numerically stable for parallel (d -> +1) and antiparallel (d -> -1, ~180 deg) vectors.
    """
    ua = unit(np.asarray(a, dtype=np.float64))
    ub = unit(np.asarray(b, dtype=np.float64))
    d = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    c = np.cross(ua, ub)
    sin_t = float(np.linalg.norm(c))
    if d > 0.0 and sin_t < 1e-12:
        return np.eye(3, dtype=np.float64)
    if d < 0.0 and sin_t < 1e-12:
        ref = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(ua)))]
        ax = unit(np.cross(ua, ref))
        return Rotation.from_rotvec(np.pi * ax).as_matrix()
    angle = float(np.arctan2(sin_t, d))
    ax = c / sin_t
    return Rotation.from_rotvec(angle * ax).as_matrix()


def quat_geodesic_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    """Geodesic angle difference in degrees in [0, 180] (numerically accurate near 0 deg)."""
    a = quat_normalize(q1_wxyz)
    b = quat_normalize(q2_wxyz)
    # Align hemisphere so dot >= 0, then use 2 * arcsin(||a - b|| / 2) to avoid arccos(1 - eps) loss
    sign = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    diff_norm = np.linalg.norm(a - sign * b, axis=-1)
    return np.degrees(2.0 * np.arcsin(np.clip(0.5 * diff_norm, 0.0, 1.0)))


def mat_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Geodesic angle difference in degrees between SO(3) matrices (accurate near 0 deg)."""
    dR = np.matmul(np.swapaxes(R1, -1, -2), R2)
    # Use Frobenius norm of (dR - I): ||dR - I||_F = 2 * sqrt(2) * sin(theta / 2)
    eye = np.eye(3, dtype=np.float64)
    frob = np.linalg.norm(dR - eye, axis=(-2, -1))
    return np.degrees(2.0 * np.arcsin(np.clip(frob / (2.0 * np.sqrt(2.0)), 0.0, 1.0)))


def swing_twist_decompose(R_rel: np.ndarray, twist_axis: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Decompose relative SO(3) `R_rel = R_swing @ R_twist` around unit `twist_axis`.

    Returns `(swing_deg, twist_deg, R_swing, R_twist)` with angles in [0, 180].
    """
    ax = unit(np.asarray(twist_axis, dtype=np.float64))
    q_xyzw = Rotation.from_matrix(np.asarray(R_rel, dtype=np.float64)).as_quat()
    v = q_xyzw[:3]
    w = q_xyzw[3]
    proj = float(np.dot(v, ax)) * ax
    qt = np.array([proj[0], proj[1], proj[2], w], dtype=np.float64)
    nt = float(np.linalg.norm(qt))
    if nt < 1e-10:
        twist_deg = 180.0
        R_twist = Rotation.from_rotvec(np.pi * ax).as_matrix()
        R_swing = R_rel @ R_twist.T
    else:
        qt /= nt
        twist_deg = float(np.degrees(2.0 * np.arccos(np.clip(abs(qt[3]), 0.0, 1.0))))
        R_twist = Rotation.from_quat(qt).as_matrix()
        R_swing = R_rel @ R_twist.T
    tr = float(np.trace(R_swing))
    swing_deg = float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))
    return swing_deg, twist_deg, R_swing, R_twist


def mat_to_rot6d_cols(R: np.ndarray) -> np.ndarray:
    """Convert SO(3) matrix [..., 3, 3] to column-order 6D representation [..., 6] (first two columns)."""
    R64 = np.asarray(R, dtype=np.float64)
    return np.concatenate([R64[..., :, 0], R64[..., :, 1]], axis=-1)


def rot6d_cols_to_mat(r6: np.ndarray) -> np.ndarray:
    """Recover SO(3) matrix [..., 3, 3] from column-order 6D representation [..., 6] via Gram-Schmidt."""
    arr = np.asarray(r6, dtype=np.float64)
    c0 = unit(arr[..., 0:3])
    c1_raw = arr[..., 3:6] - np.sum(c0 * arr[..., 3:6], axis=-1, keepdims=True) * c0
    c1 = unit(c1_raw)
    c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=-1)
