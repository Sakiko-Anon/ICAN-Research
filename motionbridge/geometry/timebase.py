"""Timeline construction and validity-aware resampling without hiding occlusions."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from motionbridge.geometry.rotations import (
    align_vectors,
    make_quat_hemisphere_continuous,
    unit,
)
from motionbridge.schema.observation import Provenance


def build_target_timeline(
    src_timestamps: np.ndarray,
    src_frame_ids: np.ndarray,
    *,
    target_fps: float = 30.0,
    num_frames: Optional[int] = None,
    start_time: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build uniform target timeline preserving exact real-time duration and source FPS mapping.

    Never confuses downsampled MoCap frame indices with 30 FPS video frames.
    """
    src_t = np.asarray(src_timestamps, dtype=np.float64)
    t0 = float(src_t[0]) if start_time is None else float(start_time)
    if num_frames is None:
        if len(src_t) >= 2:
            dur = float(src_t[-1] - t0)
            n_out = int(round(dur * target_fps)) + 1
        else:
            n_out = 1
    else:
        n_out = int(num_frames)
    dst_t = t0 + np.arange(n_out, dtype=np.float64) / float(target_fps)

    # Map each dst timestamp to exact matching source frame ID if present, otherwise nearest integer video frame
    dst_src_ids = np.full((n_out,), -1, dtype=np.int64)
    src_ids = np.asarray(src_frame_ids, dtype=np.int64)
    valid_src_id = np.all(src_ids >= 0) and len(src_ids) == len(src_t)
    if valid_src_id:
        # Infer video frame index linearly from timestamp when exact match doesn't exist
        for i, t in enumerate(dst_t):
            idx = int(np.argmin(np.abs(src_t - t)))
            if abs(float(src_t[idx]) - float(t)) <= 1e-4:
                dst_src_ids[i] = int(src_ids[idx])
            else:
                dst_src_ids[i] = int(round(float(t) * float(target_fps)))
    return dst_t, dst_src_ids


def _bracket_indices(src_t: np.ndarray, t: float) -> tuple[int, int, float, bool]:
    """Return (lo, hi, alpha, is_exact) for timestamp `t` in sorted `src_t`."""
    n = len(src_t)
    if n == 1:
        return 0, 0, 0.0, abs(t - float(src_t[0])) <= 1e-5
    if t <= float(src_t[0]) + 1e-6:
        return 0, 0, 0.0, abs(t - float(src_t[0])) <= 1e-5
    if t >= float(src_t[-1]) - 1e-6:
        return n - 1, n - 1, 0.0, abs(t - float(src_t[-1])) <= 1e-5
    lo = int(np.searchsorted(src_t, t, side="right") - 1)
    lo = max(0, min(lo, n - 2))
    hi = lo + 1
    if abs(t - float(src_t[lo])) <= 1e-5:
        return lo, lo, 0.0, True
    if abs(t - float(src_t[hi])) <= 1e-5:
        return hi, hi, 0.0, True
    dt = float(src_t[hi] - src_t[lo])
    alpha = float(np.clip((t - float(src_t[lo])) / max(dt, 1e-12), 0.0, 1.0))
    return lo, hi, alpha, False


def _slerp_unit_vec(v0: np.ndarray, v1: np.ndarray, alpha: float) -> np.ndarray:
    """Exact geodesic spherical interpolation on S^2 between two unit vectors."""
    u0 = unit(v0)
    u1 = unit(v1)
    dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return unit((1.0 - alpha) * u0 + alpha * u1)
    if dot < -1.0 + 1e-10:
        R = align_vectors(u0, u1)
        rv = Rotation.from_matrix(R).as_rotvec()
        return unit(Rotation.from_rotvec(alpha * rv).as_matrix() @ u0)
    theta = float(np.arccos(dot))
    s = float(np.sin(theta))
    return unit((np.sin((1.0 - alpha) * theta) / s) * u0 + (np.sin(alpha * theta) / s) * u1)


def resample_directions(
    src_t: np.ndarray,
    src_dirs: np.ndarray,
    src_valid: np.ndarray,
    dst_t: np.ndarray,
    *,
    max_gap_s: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample unit direction sequences [T_src, K, 3] -> [T_dst, K, 3] via geodesic S^2 SLERP.

    Strictly preserves `OBSERVED` vs `RESAMPLED` vs `OCCLUDED_INTERP`/`UNKNOWN`:
      - A resampled frame is marked valid (`RESAMPLED`) ONLY if both bracketing source
        frames are valid and separated by <= `max_gap_s` (if specified).
      - Across occlusions, valid is strictly False (never pretends long occlusions are observed).
    """
    src_t = np.asarray(src_t, dtype=np.float64)
    src_dirs = np.asarray(src_dirs, dtype=np.float64)
    src_valid = np.asarray(src_valid, dtype=bool)
    dst_t = np.asarray(dst_t, dtype=np.float64)

    T_dst = len(dst_t)
    K = src_dirs.shape[1]
    out_dirs = np.full((T_dst, K, 3), np.nan, dtype=np.float64)
    out_valid = np.zeros((T_dst, K), dtype=bool)
    out_prov = np.full((T_dst, K), Provenance.UNKNOWN, dtype="<U32")

    for i, t in enumerate(dst_t):
        lo, hi, alpha, is_exact = _bracket_indices(src_t, float(t))
        gap_ok = True if max_gap_s is None else (float(src_t[hi] - src_t[lo]) <= float(max_gap_s) + 1e-9)
        for k in range(K):
            if is_exact:
                if src_valid[lo, k]:
                    out_dirs[i, k] = unit(src_dirs[lo, k])
                    out_valid[i, k] = True
                    out_prov[i, k] = Provenance.OBSERVED
                else:
                    out_prov[i, k] = Provenance.OCCLUDED_INTERP if np.all(np.isfinite(src_dirs[lo, k])) else Provenance.UNKNOWN
                    if np.all(np.isfinite(src_dirs[lo, k])) and np.linalg.norm(src_dirs[lo, k]) > 1e-8:
                        out_dirs[i, k] = unit(src_dirs[lo, k])
            else:
                if src_valid[lo, k] and src_valid[hi, k] and gap_ok:
                    out_dirs[i, k] = _slerp_unit_vec(src_dirs[lo, k], src_dirs[hi, k], alpha)
                    out_valid[i, k] = True
                    out_prov[i, k] = Provenance.RESAMPLED
                else:
                    # Do NOT mark valid across missing/occluded span!
                    out_valid[i, k] = False
                    out_prov[i, k] = Provenance.OCCLUDED_INTERP if (
                        np.all(np.isfinite(src_dirs[lo, k])) and np.all(np.isfinite(src_dirs[hi, k]))
                    ) else Provenance.UNKNOWN
    return out_dirs, out_valid, out_prov


def resample_quaternions(
    src_t: np.ndarray,
    src_quats_wxyz: np.ndarray,
    src_valid: np.ndarray,
    dst_t: np.ndarray,
    *,
    max_gap_s: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample quaternion sequences [T_src, J, 4] (wxyz) -> [T_dst, J, 4] via shortest-path SLERP."""
    src_t = np.asarray(src_t, dtype=np.float64)
    src_q = np.asarray(src_quats_wxyz, dtype=np.float64)
    src_valid = np.asarray(src_valid, dtype=bool)
    dst_t = np.asarray(dst_t, dtype=np.float64)

    T_dst = len(dst_t)
    J = src_q.shape[1]
    out_q = np.full((T_dst, J, 4), np.nan, dtype=np.float64)
    out_valid = np.zeros((T_dst, J), dtype=bool)
    out_prov = np.full((T_dst, J), Provenance.UNKNOWN, dtype="<U32")

    # Pre-build scipy Slerp per joint on valid frames when contiguous, or direct pair SLERP
    for j in range(J):
        q_j = src_q[:, j].copy()
        v_j = src_valid[:, j]
        # Hemisphere-align valid entries
        prev = None
        for idx in range(len(src_t)):
            if v_j[idx] and np.all(np.isfinite(q_j[idx])):
                q_j[idx] = q_j[idx] / max(float(np.linalg.norm(q_j[idx])), 1e-12)
                if prev is not None and float(np.dot(q_j[idx], prev)) < 0.0:
                    q_j[idx] = -q_j[idx]
                prev = q_j[idx]

        for i, t in enumerate(dst_t):
            lo, hi, alpha, is_exact = _bracket_indices(src_t, float(t))
            gap_ok = True if max_gap_s is None else (float(src_t[hi] - src_t[lo]) <= float(max_gap_s) + 1e-9)
            if is_exact:
                if v_j[lo]:
                    out_q[i, j] = q_j[lo]
                    out_valid[i, j] = True
                    out_prov[i, j] = Provenance.OBSERVED
            else:
                if v_j[lo] and v_j[hi] and gap_ok:
                    q_pair = np.stack([q_j[lo], q_j[hi]], axis=0)
                    if float(np.dot(q_pair[0], q_pair[1])) < 0.0:
                        q_pair[1] = -q_pair[1]
                    if float(np.max(np.abs(q_pair[0] - q_pair[1]))) < 1e-12:
                        out_q[i, j] = q_pair[0]
                    else:
                        xyzw = q_pair[:, [1, 2, 3, 0]]
                        rq = Slerp([0.0, 1.0], Rotation.from_quat(xyzw))([alpha]).as_quat()[0]
                        out_q[i, j] = rq[[3, 0, 1, 2]]
                    out_valid[i, j] = True
                    out_prov[i, j] = Provenance.RESAMPLED
                else:
                    out_valid[i, j] = False
                    out_prov[i, j] = Provenance.UNKNOWN

        # Enforce hemisphere continuity across valid output frames
        valid_idxs = np.where(out_valid[:, j])[0]
        if len(valid_idxs) >= 2:
            out_q[valid_idxs, j] = make_quat_hemisphere_continuous(out_q[valid_idxs, j])

    return out_q, out_valid, out_prov


def resample_positions(
    src_t: np.ndarray,
    src_pos: np.ndarray,
    src_valid: np.ndarray,
    dst_t: np.ndarray,
    *,
    max_gap_s: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample 3D position arrays [T_src, N, 3] -> [T_dst, N, 3] with strict validity tracking."""
    src_t = np.asarray(src_t, dtype=np.float64)
    src_pos = np.asarray(src_pos, dtype=np.float64)
    src_valid = np.asarray(src_valid, dtype=bool)
    dst_t = np.asarray(dst_t, dtype=np.float64)

    T_dst = len(dst_t)
    N = src_pos.shape[1]
    out_p = np.full((T_dst, N, 3), np.nan, dtype=np.float64)
    out_valid = np.zeros((T_dst, N), dtype=bool)
    out_prov = np.full((T_dst, N), Provenance.UNKNOWN, dtype="<U32")

    for i, t in enumerate(dst_t):
        lo, hi, alpha, is_exact = _bracket_indices(src_t, float(t))
        gap_ok = True if max_gap_s is None else (float(src_t[hi] - src_t[lo]) <= float(max_gap_s) + 1e-9)
        for n in range(N):
            if is_exact:
                if src_valid[lo, n]:
                    out_p[i, n] = src_pos[lo, n]
                    out_valid[i, n] = True
                    out_prov[i, n] = Provenance.OBSERVED
            else:
                if src_valid[lo, n] and src_valid[hi, n] and gap_ok:
                    out_p[i, n] = (1.0 - alpha) * src_pos[lo, n] + alpha * src_pos[hi, n]
                    out_valid[i, n] = True
                    out_prov[i, n] = Provenance.RESAMPLED
                else:
                    out_valid[i, n] = False
                    out_prov[i, n] = Provenance.UNKNOWN
    return out_p, out_valid, out_prov
