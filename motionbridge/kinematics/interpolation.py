"""Zero-leakage SLERP / PCHIP interpolation, sparse keyframe selection, and R5 refinement."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from motionbridge.geometry.rotations import (
    make_quat_hemisphere_continuous,
    quat_normalize,
)
from motionbridge.kinematics.fk import forward_kinematics
from motionbridge.schema.rig import SkeletonSpec


def select_sparse_keyframes(
    num_frames: int,
    valid_frames: Optional[np.ndarray] = None,
    *,
    explicit_indices: Optional[list[int]] = None,
    stride: Optional[int] = None,
    include_last: bool = True,
    extra_indices: Optional[list[int]] = None,
    window: Optional[tuple[int, int]] = None,
    allow_invalid_fallback: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Select sparse keyframe indices without silently promoting invalid frames.

    If `valid_frames` is provided, invalid frames are excluded unless `allow_invalid_fallback=True`
    (in which case an explicit warning is returned).
    """
    warnings: list[str] = []
    cand: set[int] = set()
    if explicit_indices is not None:
        for idx in explicit_indices:
            if 0 <= int(idx) < num_frames:
                cand.add(int(idx))
    elif stride is not None and int(stride) > 0:
        cand.update(range(0, num_frames, int(stride)))
        cand.add(0)
        if include_last and num_frames > 0:
            cand.add(num_frames - 1)
        if window is not None:
            wlo, whi = int(window[0]), int(window[1])
            cand.update(i for i in (wlo, whi - 1) if 0 <= i < num_frames)
            cand.update(i for i in range(wlo, whi, int(stride)) if 0 <= i < num_frames)
    else:
        cand.update(range(num_frames))

    if extra_indices:
        for idx in extra_indices:
            if 0 <= int(idx) < num_frames:
                cand.add(int(idx))

    sorted_cand = sorted(cand)
    if valid_frames is None:
        return np.asarray(sorted_cand, dtype=np.int32), warnings

    vf = np.asarray(valid_frames, dtype=bool)
    filtered = [i for i in sorted_cand if vf[i]]
    dropped = [i for i in sorted_cand if not vf[i]]
    if dropped:
        warnings.append(f"Excluded {len(dropped)} invalid candidate keyframe(s): {dropped[:10]}")
    if len(filtered) < 2:
        if allow_invalid_fallback and len(sorted_cand) >= 1:
            warnings.append(
                f"Only {len(filtered)} valid keyframe(s) available; fell back to unfiltered candidates per policy."
            )
            return np.asarray(sorted_cand, dtype=np.int32), warnings
        if len(filtered) == 0:
            raise ValueError("No valid keyframes remain after filtering invalid frames (and fallback disabled).")
    return np.asarray(filtered, dtype=np.int32), warnings


def _interp_quat_channel_slerp(
    obs_t: np.ndarray,
    obs_q_wxyz: np.ndarray,
    dst_t: np.ndarray,
) -> np.ndarray:
    """Strictly read `obs_q_wxyz` at `obs_t` and evaluate shortest-path SLERP at `dst_t`."""
    q_cont = make_quat_hemisphere_continuous(obs_q_wxyz)
    if len(obs_t) == 1 or float(np.max(np.abs(q_cont - q_cont[0]))) < 1e-10:
        return np.repeat(q_cont[:1], len(dst_t), axis=0)
    t_clamped = np.clip(dst_t, float(obs_t[0]), float(obs_t[-1]))
    xyzw = q_cont[:, [1, 2, 3, 0]]
    rq = Slerp(obs_t, Rotation.from_quat(xyzw))(t_clamped).as_quat()[:, [3, 0, 1, 2]]
    return make_quat_hemisphere_continuous(rq)


def _interp_quat_channel_pchip(
    obs_t: np.ndarray,
    obs_q_wxyz: np.ndarray,
    dst_t: np.ndarray,
) -> np.ndarray:
    """Strictly read `obs_q_wxyz` at `obs_t` and evaluate unwrapped incremental rotvec PCHIP at `dst_t`."""
    q_cont = make_quat_hemisphere_continuous(obs_q_wxyz)
    if len(obs_t) == 1 or float(np.max(np.abs(q_cont - q_cont[0]))) < 1e-10:
        return np.repeat(q_cont[:1], len(dst_t), axis=0)
    if len(obs_t) == 2:
        return _interp_quat_channel_slerp(obs_t, q_cont, dst_t)
    t_clamped = np.clip(dst_t, float(obs_t[0]), float(obs_t[-1]))
    r0 = Rotation.from_quat(q_cont[0, [1, 2, 3, 0]])
    r_rel = r0.inv() * Rotation.from_quat(q_cont[:, [1, 2, 3, 0]])
    rv = r_rel.as_rotvec()
    # Unwrap axis-angle jumps across +/- pi
    for i in range(1, len(rv)):
        if float(np.linalg.norm(rv[i] - rv[i - 1])) > np.pi:
            ang = float(np.linalg.norm(rv[i]))
            if ang > 1e-8:
                alt = rv[i] * (1.0 - 2.0 * np.pi / ang)
                if float(np.linalg.norm(alt - rv[i - 1])) < float(np.linalg.norm(rv[i] - rv[i - 1])):
                    rv[i] = alt
    rv_dst = np.stack([PchipInterpolator(obs_t, rv[:, c])(t_clamped) for c in range(3)], axis=-1)
    rq = (r0 * Rotation.from_rotvec(rv_dst)).as_quat()[:, [3, 0, 1, 2]]
    return make_quat_hemisphere_continuous(rq)


def _interpolate_poses_common(
    timestamps: np.ndarray,
    local_rotations: np.ndarray,
    root_positions: np.ndarray,
    obs_joint_mask: np.ndarray,
    obs_root_mask: np.ndarray,
    skeleton: SkeletonSpec,
    *,
    method: str,
    fallback_local: Optional[np.ndarray] = None,
    fallback_root: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZERO-LEAKAGE per-joint temporal interpolator.

    STRICT INVARIANT: Entries where `obs_joint_mask[t, j]` is False or `obs_root_mask[t]` is False
    are NEVER read! Replacing hidden entries with NaN or arbitrary values produces bit-identical output.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    T = len(ts)
    J = skeleton.num_joints
    jm = np.asarray(obs_joint_mask, dtype=bool)
    rm = np.asarray(obs_root_mask, dtype=bool)

    fb_q = (
        skeleton.rest_local_rotations.astype(np.float64)
        if fallback_local is None
        else np.asarray(fallback_local, dtype=np.float64)
    )
    fb_r = (
        skeleton.rest_global_positions[skeleton.root_idx].astype(np.float64)
        if fallback_root is None
        else np.asarray(fallback_root, dtype=np.float64)
    )

    out_q = np.empty((T, J, 4), dtype=np.float64)
    for j in range(J):
        idx = np.where(jm[:, j])[0]
        if len(idx) == 0:
            out_q[:, j] = fb_q[j] if fb_q.ndim == 2 else fb_q[:, j]
            continue
        obs_t = ts[idx]
        obs_q = np.asarray(local_rotations[idx, j], dtype=np.float64)
        if method == "slerp":
            out_q[:, j] = _interp_quat_channel_slerp(obs_t, obs_q, ts)
        elif method == "pchip":
            out_q[:, j] = _interp_quat_channel_pchip(obs_t, obs_q, ts)
        else:
            raise ValueError(f"Unknown interpolation method: {method!r}")

    r_idx = np.where(rm)[0]
    out_r = np.empty((T, 3), dtype=np.float64)
    if len(r_idx) == 0:
        out_r[:] = fb_r if fb_r.ndim == 1 else fb_r
    elif len(r_idx) == 1:
        out_r[:] = np.asarray(root_positions[r_idx[0]], dtype=np.float64)
    else:
        obs_tr = ts[r_idx]
        obs_r = np.asarray(root_positions[r_idx], dtype=np.float64)
        t_clamped = np.clip(ts, float(obs_tr[0]), float(obs_tr[-1]))
        for c in range(3):
            if method == "pchip" and len(r_idx) >= 3:
                out_r[:, c] = PchipInterpolator(obs_tr, obs_r[:, c])(t_clamped)
            else:
                out_r[:, c] = np.interp(t_clamped, obs_tr, obs_r[:, c])

    gpos, _ = forward_kinematics(out_q, out_r, skeleton)
    return gpos, out_q, out_r


def interpolate_poses_slerp(
    timestamps: np.ndarray,
    local_rotations: np.ndarray,
    root_positions: np.ndarray,
    obs_joint_mask: np.ndarray,
    obs_root_mask: np.ndarray,
    skeleton: SkeletonSpec,
    *,
    fallback_local: Optional[np.ndarray] = None,
    fallback_root: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-leakage shortest-path SLERP + linear root translation interpolation."""
    return _interpolate_poses_common(
        timestamps,
        local_rotations,
        root_positions,
        obs_joint_mask,
        obs_root_mask,
        skeleton,
        method="slerp",
        fallback_local=fallback_local,
        fallback_root=fallback_root,
    )


def interpolate_poses_pchip(
    timestamps: np.ndarray,
    local_rotations: np.ndarray,
    root_positions: np.ndarray,
    obs_joint_mask: np.ndarray,
    obs_root_mask: np.ndarray,
    skeleton: SkeletonSpec,
    *,
    fallback_local: Optional[np.ndarray] = None,
    fallback_root: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-leakage unwrapped rotvec PCHIP + root PCHIP interpolation."""
    return _interpolate_poses_common(
        timestamps,
        local_rotations,
        root_positions,
        obs_joint_mask,
        obs_root_mask,
        skeleton,
        method="pchip",
        fallback_local=fallback_local,
        fallback_root=fallback_root,
    )


def kinematic_refine_r5(
    gen_local_rotations: np.ndarray,
    gen_root_positions: np.ndarray,
    init_local_rotations: np.ndarray,
    init_root_positions: np.ndarray,
    obs_joint_mask: np.ndarray,
    obs_root_mask: np.ndarray,
    skeleton: SkeletonSpec,
    *,
    blend_k: int = 3,
    smooth_win: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-mutating R5 kinematic consistency post-processing (generalized for any SkeletonSpec).

    1. Gentle sign-aligned quaternion smoothing on unobserved entries only.
    2. Raised-cosine boundary blending over `blend_k` frames near observed entries.
    3. Exact preservation of observed entries from `init_*`.
    4. Exact fixed-bone-length FK recomputation.
    """
    T, J = gen_local_rotations.shape[:2]
    q = quat_normalize(gen_local_rotations).copy()
    r = np.asarray(gen_root_positions, dtype=np.float64).copy()
    q_init = quat_normalize(init_local_rotations)
    r_init = np.asarray(init_root_positions, dtype=np.float64)
    jm = np.asarray(obs_joint_mask, dtype=bool)
    rm = np.asarray(obs_root_mask, dtype=bool)

    if smooth_win >= 3:
        half = smooth_win // 2
        q_s = q.copy()
        r_s = r.copy()
        for t in range(T):
            lo = max(0, t - half)
            hi = min(T, t + half + 1)
            for j in range(J):
                if jm[t, j]:
                    continue
                ref = q[t, j]
                acc = np.zeros(4, dtype=np.float64)
                for u in range(lo, hi):
                    qu = q[u, j]
                    if float(np.dot(qu, ref)) < 0.0:
                        qu = -qu
                    w = 2.0 if u == t else 1.0
                    acc += w * qu
                q_s[t, j] = acc / max(float(np.linalg.norm(acc)), 1e-12)
            if not rm[t]:
                r_s[t] = np.mean(r[lo:hi], axis=0)
        q, r = q_s, r_s

    if blend_k > 0:
        for j in range(J):
            obs_ts = np.where(jm[:, j])[0]
            if len(obs_ts) == 0:
                continue
            for t in range(T):
                if jm[t, j]:
                    q[t, j] = q_init[t, j]
                    continue
                dist = int(np.min(np.abs(obs_ts - t)))
                if dist <= blend_k:
                    w_init = 0.5 * (1.0 + np.cos(np.pi * dist / (blend_k + 1)))
                    qi = q_init[t, j]
                    qg = q[t, j]
                    if float(np.dot(qi, qg)) < 0.0:
                        qg = -qg
                    bl = w_init * qi + (1.0 - w_init) * qg
                    q[t, j] = bl / max(float(np.linalg.norm(bl)), 1e-12)

        obs_rt = np.where(rm)[0]
        if len(obs_rt) > 0:
            for t in range(T):
                if rm[t]:
                    r[t] = r_init[t]
                    continue
                dist = int(np.min(np.abs(obs_rt - t)))
                if dist <= blend_k:
                    w_init = 0.5 * (1.0 + np.cos(np.pi * dist / (blend_k + 1)))
                    r[t] = w_init * r_init[t] + (1.0 - w_init) * r[t]

    q = make_quat_hemisphere_continuous(q)
    gpos, _ = forward_kinematics(q, r, skeleton)
    return gpos, q, r
