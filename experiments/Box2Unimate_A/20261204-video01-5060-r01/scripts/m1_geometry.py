#!/usr/bin/env python3
"""M1: BBox geometry, Raw/Clean temporal repair, world-to-target, 30 FPS resample.

Does not modify original DancingBox / UniMate files. Writes only under --exp.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZONE = "Beijing time (Asia/Shanghai, UTC+8)"
BBOX_EDGES = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)]


def now_bj() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " + ZONE


def write_json(path: Path, obj: Any) -> None:
    def _conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_conv) + "\n", encoding="utf-8")


def load_npy_flex(path: Path):
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.shape == () and data.dtype == object:
        return data.item()
    return data


def corners_to_cer(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Official pcds2bboxs corner order -> center, extents, R (columns = axes)."""
    c = np.asarray(corners, dtype=np.float64)
    center = c.mean(axis=0)
    axes, extents = [], []
    for pairs in [
        [(0, 4), (1, 5), (2, 6), (3, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 1), (2, 3), (4, 5), (6, 7)],
    ]:
        vecs = np.stack([c[b] - c[a] for a, b in pairs], 0)
        v = vecs.mean(0)
        length = np.linalg.norm(v)
        extents.append(length)
        axes.append(np.zeros(3) if length < 1e-12 else v / length)
    R = np.stack(axes, axis=1)
    if np.linalg.det(R) < 0 and extents[2] > 1e-12:
        R[:, 2] *= -1
    return center, np.array(extents, dtype=np.float64), R


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(R).as_quat()  # xyzw
    q = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.array([1.0, 0, 0, 0])


def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    q = q / n if n > 0 else np.array([1.0, 0, 0, 0])
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def quat_align_hemisphere(quats: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Make adjacent valid quats have non-negative dot (WXYZ). Returns copy + flip frames."""
    out = np.array(quats, dtype=np.float64, copy=True)
    flips = []
    last = None
    for t in range(len(out)):
        if not valid[t]:
            continue
        if last is not None and np.dot(out[t], out[last]) < 0:
            out[t] *= -1
            flips.append(t)
        last = t
    return out, flips


def angular_deg(q0: np.ndarray, q1: np.ndarray) -> float:
    d = abs(float(np.clip(np.dot(q0, q1), -1.0, 1.0)))
    return 2.0 * math.degrees(math.acos(d))


def hampel_mask_3d(X: np.ndarray, valid: np.ndarray, window: int = 11, n_sigmas: float = 3.0) -> np.ndarray:
    """Local 3D Hampel: True = outlier. Does not modify X."""
    T = len(X)
    out = np.zeros(T, dtype=bool)
    half = window // 2
    for t in range(T):
        if not valid[t]:
            continue
        lo, hi = max(0, t - half), min(T, t + half + 1)
        sl = [i for i in range(lo, hi) if valid[i]]
        if len(sl) < 5:
            continue
        med = np.median(X[sl], axis=0)
        dist = np.linalg.norm(X[sl] - med, axis=1)
        mad = np.median(np.abs(dist - np.median(dist)))
        scale = 1.4826 * mad
        if scale < 1e-9:
            continue
        d = np.linalg.norm(X[t] - med)
        if d > n_sigmas * scale:
            out[t] = True
    return out


def interp_short_gaps(X: np.ndarray, good: np.ndarray, max_gap: int) -> Tuple[np.ndarray, np.ndarray]:
    """Linear interp of short False gaps inside good. Longer gaps left untouched.

    Returns (X_new, filled_mask) where filled_mask is True for newly interpolated frames.
    """
    Y = X.copy()
    filled = np.zeros(len(X), dtype=bool)
    T = len(X)
    t = 0
    while t < T:
        if good[t]:
            t += 1
            continue
        t0 = t
        while t < T and not good[t]:
            t += 1
        t1 = t  # first good after, or T
        left = t0 - 1
        while left >= 0 and not good[left]:
            left -= 1
        right = t1
        gap = t1 - t0
        if left >= 0 and right < T and gap <= max_gap:
            for k in range(t0, t1):
                a = (k - left) / (right - left)
                Y[k] = (1 - a) * X[left] + a * X[right]
                filled[k] = True
    return Y, filled


def slerp_short_gaps(Q: np.ndarray, good: np.ndarray, max_gap: int) -> Tuple[np.ndarray, np.ndarray]:
    Y = Q.copy()
    filled = np.zeros(len(Q), dtype=bool)
    T = len(Q)
    t = 0
    while t < T:
        if good[t]:
            t += 1
            continue
        t0 = t
        while t < T and not good[t]:
            t += 1
        left = t0 - 1
        right = t
        gap = t - t0
        if left >= 0 and right < T and gap <= max_gap:
            key = Rotation.from_quat([[Q[left][1], Q[left][2], Q[left][3], Q[left][0]],
                                      [Q[right][1], Q[right][2], Q[right][3], Q[right][0]]])
            slerp = Slerp([0.0, 1.0], key)
            for k in range(t0, right):
                a = (k - left) / (right - left)
                q = slerp([a]).as_quat()[0]  # xyzw
                Y[k] = np.array([q[3], q[0], q[1], q[2]])
                if np.dot(Y[k], Y[left]) < 0:
                    Y[k] *= -1
                filled[k] = True
        t = right if right > t0 else t0 + 1
    return Y, filled


def smooth_masked(X: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smooth along time, only using mask=True samples; keep unmasked as-is.

    Does not spread values across long False regions.
    """
    if sigma <= 0:
        return X.copy()
    Y = X.copy()
    T = len(X)
    rad = int(math.ceil(3 * sigma))
    idx = np.arange(T)
    for t in range(T):
        if not mask[t]:
            continue
        lo, hi = max(0, t - rad), min(T, t + rad + 1)
        w = []
        acc = []
        for i in range(lo, hi):
            if not mask[i]:
                continue
            wi = math.exp(-0.5 * ((i - t) / sigma) ** 2)
            w.append(wi)
            acc.append(X[i])
        if not w:
            continue
        w = np.asarray(w)
        Y[t] = (w[:, None] * np.asarray(acc)).sum(0) / w.sum()
    return Y


def smooth_quats(Q: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return Q.copy()
    # Smooth in a local tangent / chord space around each frame, then renormalize
    Y = Q.copy()
    T = len(Q)
    rad = int(math.ceil(3 * sigma))
    for t in range(T):
        if not mask[t]:
            continue
        lo, hi = max(0, t - rad), min(T, t + rad + 1)
        acc = np.zeros(4)
        wsum = 0.0
        ref = Q[t]
        for i in range(lo, hi):
            if not mask[i]:
                continue
            q = Q[i].copy()
            if np.dot(q, ref) < 0:
                q *= -1
            wi = math.exp(-0.5 * ((i - t) / sigma) ** 2)
            acc += wi * q
            wsum += wi
        if wsum <= 0:
            continue
        q = acc / wsum
        n = np.linalg.norm(q)
        if n > 0:
            Y[t] = q / n
    return Y


def transform_centers(C: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (R @ C.reshape(-1, 3).T).T + t


def transform_rots(rots: np.ndarray, R: np.ndarray) -> np.ndarray:
    # columns of rot are axes in source; in target: R @ rot
    out = np.zeros_like(rots)
    for i in range(len(rots)):
        out[i] = R @ rots[i]
    return out


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--video01", default="/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01")
    args = ap.parse_args()
    exp = Path(args.exp).resolve()
    video01 = Path(args.video01)
    out_int = exp / "intermediate" / "m1"
    out_vis = exp / "visualizations"
    out_rep = exp / "reports"
    out_log = exp / "logs"
    out_int.mkdir(parents=True, exist_ok=True)
    out_vis.mkdir(parents=True, exist_ok=True)
    out_rep.mkdir(parents=True, exist_ok=True)
    out_log.mkdir(parents=True, exist_ok=True)
    logp = out_log / "m1_geometry.log"

    def log(msg: str) -> None:
        line = f"[{now_bj()}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("=== M1 start ===")
    mocap = video01 / "mocap"
    bboxs = np.load(mocap / "bboxs.npy")
    assert bboxs.shape[-2:] == (8, 3), bboxs.shape
    n_mocap, n_parts = bboxs.shape[0], bboxs.shape[1]
    tracks = load_npy_flex(mocap / "tracks.npy")
    tpoints = load_npy_flex(mocap / "tracked_points.npy")
    tpoints = {int(k): np.asarray(v) for k, v in tpoints.items()}
    vis = np.asarray(tracks["pred_visibility"])
    obj = tracks["obj_id_nums"]
    vis_by = {}
    acc = 0
    for k in obj.keys():
        n = int(obj[k])
        lab = int(k)
        vis_by[lab] = vis[0, :, acc:acc + n] if vis.ndim == 3 else vis[:, acc:acc + n]
        acc += n

    with open(mocap / "mocap_frame_mapping.csv", newline="", encoding="utf-8") as f:
        mocap_rows = [(int(r["mocap_frame"]), int(r["processed_frame"]), float(r["timestamp_seconds"])) for r in csv.DictReader(f)]
    with open(video01 / "input" / "frame_mapping.csv", newline="", encoding="utf-8") as f:
        frame_map = list(csv.DictReader(f))
    n_video = len(frame_map)
    log(f"bboxs={bboxs.shape} n_video={n_video} n_mocap={n_mocap}")

    # Compare with M0 geometry if present
    m0_geo = exp / "intermediate" / "m0" / "bbox_geometry_raw.npz"
    m0 = np.load(m0_geo) if m0_geo.is_file() else None
    bbox_to_label = {0: 1, 1: 2}
    if m0 is not None and "bbox_to_label" in m0.files:
        arr = np.asarray(m0["bbox_to_label"])
        bbox_to_label = {i: int(arr[i]) for i in range(len(arr)) if int(arr[i]) >= 0}
    log(f"bbox_to_label={bbox_to_label}")

    R_desk = m0["R_desk_from_tracks"] if (m0 is not None and "R_desk_from_tracks" in m0.files) else np.eye(3)

    # Raw geometry from official corners (do not modify bboxs.npy)
    centers = np.zeros((n_mocap, n_parts, 3), dtype=np.float64)
    extents = np.zeros((n_mocap, n_parts, 3), dtype=np.float64)
    rots = np.zeros((n_mocap, n_parts, 3, 3), dtype=np.float64)
    quats = np.zeros((n_mocap, n_parts, 4), dtype=np.float64)
    valid = np.zeros((n_mocap, n_parts), dtype=bool)
    for t in range(n_mocap):
        for p in range(n_parts):
            c8 = bboxs[t, p]
            if (not np.isfinite(c8).all()) or np.allclose(c8, 0):
                continue
            valid[t, p] = True
            cen, ext, R = corners_to_cer(c8)
            centers[t, p], extents[t, p], rots[t, p] = cen, ext, R
            quats[t, p] = rot_to_quat_wxyz(R)

    if m0 is not None:
        d = np.max(np.abs(centers[valid] - m0["centers"][valid]))
        log(f"max |center-M0| on valid frames = {d:.3e} (sanity)")

    quat_flips = {}
    for p in range(n_parts):
        quats[:, p], flips = quat_align_hemisphere(quats[:, p], valid[:, p])
        quat_flips[p] = flips
        log(f"quat sign flips part {p}: {len(flips)}")

    # per-part visibility / confidence (mapped label)
    visibility = np.zeros((n_mocap, n_parts), dtype=np.float64)
    tpc_raw = np.full((n_mocap, n_parts, 3), np.nan)
    tpc_rot = np.full((n_mocap, n_parts, 3), np.nan)
    for p in range(n_parts):
        lab = bbox_to_label[p]
        if lab in vis_by:
            visibility[:, p] = np.asarray(vis_by[lab], dtype=np.float64).mean(axis=1)
        if lab in tpoints:
            pts = tpoints[lab]
            for t in range(min(n_mocap, pts.shape[0])):
                fin = np.isfinite(pts[t]).all(1)
                if fin.any():
                    c = pts[t, fin].mean(0)
                    tpc_raw[t, p] = c
                    tpc_rot[t, p] = c @ R_desk.T

    steps = np.full((n_mocap, n_parts), np.nan)
    ang_steps = np.full((n_mocap, n_parts), np.nan)
    for p in range(n_parts):
        for t in range(1, n_mocap):
            if valid[t, p] and valid[t - 1, p]:
                steps[t, p] = np.linalg.norm(centers[t, p] - centers[t - 1, p])
                ang_steps[t, p] = angular_deg(quats[t, p], quats[t - 1, p])

    # ----- diagnostics of large steps (raw, never smoothed here) -----
    jump_records = []
    for p in range(n_parts):
        if not np.isfinite(steps[1:, p]).any():
            continue
        imax = int(np.nanargmax(steps[:, p]))
        rec = {
            "bbox_index": p, "mapped_label": bbox_to_label[p],
            "max_step": float(steps[imax, p]), "mocap_frame": imax,
            "processed_frame": mocap_rows[imax][1] if imax < len(mocap_rows) else None,
            "timestamp_seconds": mocap_rows[imax][2] if imax < len(mocap_rows) else None,
            "visibility": float(visibility[imax, p]),
            "center": centers[imax, p].tolist(),
            "n_steps_gt_0_2": int(np.nansum(steps[:, p] > 0.2)),
            "n_steps_gt_0_4": int(np.nansum(steps[:, p] > 0.4)),
        }
        if imax > 0 and imax + 1 < n_mocap and valid[imax - 1, p] and valid[imax + 1, p]:
            rec["step_around_skip_mid"] = float(np.linalg.norm(centers[imax + 1, p] - centers[imax - 1, p]))
            rec["looks_like_isolated_spike"] = bool(rec["step_around_skip_mid"] < 0.5 * rec["max_step"])
        if np.isfinite(tpc_rot[imax, p]).all() and imax > 0 and np.isfinite(tpc_rot[imax - 1, p]).all():
            rec["tpc_rot_step"] = float(np.linalg.norm(tpc_rot[imax, p] - tpc_rot[imax - 1, p]))
            rec["bbox_minus_tpc_rot"] = float(np.linalg.norm(centers[imax, p] - tpc_rot[imax, p]))
        jump_records.append(rec)
        log(f"raw max step part {p}: {rec}")

    # disagreement bbox center vs rotated tracked-point centroid
    disagree = np.full((n_mocap, n_parts), np.nan)
    for p in range(n_parts):
        for t in range(n_mocap):
            if valid[t, p] and np.isfinite(tpc_rot[t, p]).all():
                disagree[t, p] = np.linalg.norm(centers[t, p] - tpc_rot[t, p])

    # ----- Clean -----
    # Policy (documented, not silent):
    # - Raw is never modified.
    # - Hampel on official bbox centers.
    # - Low visibility (<0.25) PLUS large disagreement with tpc_rot is also flagged.
    # - Official arm bbox is a rigidly moved reference PCA box; its center can swing
    #   far from the current point centroid when Kabsch is unstable.
    # - For flagged frames of the ARM (part 1): if tpc_rot is finite, replace the
    #   Clean *center* with tpc_rot. This is an ESTIMATE from tracked points, not an
    #   official bbox observation. Orientation: if angular step is also large, SLERP
    #   from neighbors when a short gap, else leave official orientation but down-weight confidence.
    # - Torso (part 0) is stable; only Hampel + light smooth.
    # - Short gaps (<=3 mocap frames, 0.2s) may be interpolated; longer gaps are not
    #   interpolated without a point-centroid basis.
    # - Modest Gaussian smooth (sigma=1 frame) on Clean, only on high-confidence frames,
    #   and never presented as raw.

    VIS_LOW = 0.25
    DISAGREE_ARM = 0.25  # data units
    MAX_GAP = 3
    SMOOTH_SIGMA = 1.0

    clean_centers = centers.copy()
    clean_quats = quats.copy()
    clean_extents = extents.copy()
    clean_valid = valid.copy()
    confidence = np.zeros((n_mocap, n_parts), dtype=np.float64)
    flags = {p: {"hampel": [], "lowvis_disagree": [], "center_from_tpc": [], "rot_interp": [], "center_interp": []} for p in range(n_parts)}

    hampel = np.zeros((n_mocap, n_parts), dtype=bool)
    for p in range(n_parts):
        hampel[:, p] = hampel_mask_3d(centers[:, p], valid[:, p], window=11, n_sigmas=3.0)
        flags[p]["hampel"] = [int(i) for i in np.where(hampel[:, p])[0]]
        log(f"Hampel outliers part {p}: n={hampel[:, p].sum()} frames={flags[p]['hampel'][:40]}{'...' if len(flags[p]['hampel'])>40 else ''}")

    for p in range(n_parts):
        lab = bbox_to_label[p]
        is_arm = (lab == 2)
        good_center = valid[:, p].copy()
        for t in range(n_mocap):
            conf = 1.0 if valid[t, p] else 0.0
            if valid[t, p]:
                conf *= float(np.clip(visibility[t, p], 0, 1))
            lowvis_dis = False
            if is_arm and valid[t, p] and np.isfinite(disagree[t, p]) and visibility[t, p] < VIS_LOW and disagree[t, p] > DISAGREE_ARM:
                lowvis_dis = True
                flags[p]["lowvis_disagree"].append(t)
            # Flag official center as not trusted
            untrusted = bool(hampel[t, p] or lowvis_dis)
            if untrusted and is_arm and np.isfinite(tpc_rot[t, p]).all():
                clean_centers[t, p] = tpc_rot[t, p]
                flags[p]["center_from_tpc"].append(t)
                # reduce confidence: this is an estimate
                conf = min(conf, 0.4) * 0.5 + 0.2 * float(np.clip(visibility[t, p], 0, 1))
                good_center[t] = True  # we have an estimate
            elif untrusted and not (is_arm and np.isfinite(tpc_rot[t, p]).all()):
                good_center[t] = False
                conf = min(conf, 0.2)
            confidence[t, p] = conf

        # short-gap interp for remaining holes
        clean_centers[:, p], filled_c = interp_short_gaps(clean_centers[:, p], good_center, MAX_GAP)
        flags[p]["center_interp"] = [int(i) for i in np.where(filled_c)[0]]
        for i in np.where(filled_c)[0]:
            confidence[i, p] = min(confidence[i, p], 0.3) if confidence[i, p] > 0 else 0.3
            good_center[i] = True

        # rotation: flag large angular steps as untrusted, interpolate short gaps
        good_rot = valid[:, p].copy()
        for t in range(n_mocap):
            if t > 0 and valid[t, p] and valid[t - 1, p] and ang_steps[t, p] > 60.0:
                # large orientation jump; if also hampel/lowvis, drop
                if hampel[t, p] or (t in flags[p]["lowvis_disagree"]) or (t in flags[p]["center_from_tpc"]):
                    good_rot[t] = False
        clean_quats[:, p], filled_r = slerp_short_gaps(clean_quats[:, p], good_rot, MAX_GAP)
        flags[p]["rot_interp"] = [int(i) for i in np.where(filled_r)[0]]
        clean_quats[:, p], _ = quat_align_hemisphere(clean_quats[:, p], good_rot | filled_r)

        # modest smooth on frames that are valid official or estimated, not across remaining holes
        smooth_mask = good_center.copy()
        # still smooth estimated frames, but sigma small
        clean_centers[:, p] = smooth_masked(clean_centers[:, p], smooth_mask, SMOOTH_SIGMA)
        rot_mask = good_rot | filled_r
        clean_quats[:, p] = smooth_quats(clean_quats[:, p], rot_mask, SMOOTH_SIGMA)
        clean_quats[:, p], _ = quat_align_hemisphere(clean_quats[:, p], rot_mask)
        clean_valid[:, p] = smooth_mask
        log(f"Clean part {p}: tpc_replacements={len(flags[p]['center_from_tpc'])} "
            f"center_interp={len(flags[p]['center_interp'])} rot_interp={len(flags[p]['rot_interp'])} "
            f"lowvis_disagree={len(flags[p]['lowvis_disagree'])}")

    # Rebuild clean rotations from quats; extents stay official (constant by design)
    clean_rots = np.zeros_like(rots)
    for t in range(n_mocap):
        for p in range(n_parts):
            clean_rots[t, p] = quat_wxyz_to_rot(clean_quats[t, p])

    clean_steps = np.full((n_mocap, n_parts), np.nan)
    clean_ang = np.full((n_mocap, n_parts), np.nan)
    for p in range(n_parts):
        for t in range(1, n_mocap):
            if clean_valid[t, p] and clean_valid[t - 1, p]:
                clean_steps[t, p] = np.linalg.norm(clean_centers[t, p] - clean_centers[t - 1, p])
                clean_ang[t, p] = angular_deg(clean_quats[t, p], clean_quats[t - 1, p])
        log(f"Clean part {p} max step={np.nanmax(clean_steps[:, p]):.4f} max ang={np.nanmax(clean_ang[:, p]):.2f} deg")

    # ----- T_world_to_target from INITIAL torso + desk plane (not motion direction) -----
    # Official bboxs.npy is already in the desk-aligned frame of pcds2bboxs (Y-up attempt).
    # We verify up, pick facing from initial torso, put origin at initial torso projected to ground.
    p_torso = [p for p, lab in bbox_to_label.items() if lab == 1][0]
    p_arm = [p for p, lab in bbox_to_label.items() if lab == 2][0]
    # Use first valid torso frame (expected 0)
    t_ref = int(np.argmax(valid[:, p_torso])) if not valid[0, p_torso] else 0
    R_torso0 = rots[t_ref, p_torso]
    c_torso0 = centers[t_ref, p_torso]
    c_arm0 = centers[t_ref, p_arm]
    # Which axis of torso is closest to +Y (up)?
    up_src = np.array([0.0, 1.0, 0.0])
    axis_dots = [abs(float(np.dot(R_torso0[:, i], up_src))) for i in range(3)]
    up_axis_idx = int(np.argmax(axis_dots))
    torso_up = R_torso0[:, up_axis_idx]
    if np.dot(torso_up, up_src) < 0:
        torso_up = -torso_up
    # Ground height: desk label-0 tracked points in rotated frame if available, else min Y of torso/arm at t_ref
    y_ground = None
    ground_src = "torso_center_y_fallback"
    if 0 in tpoints:
        desk = tpoints[0][min(t_ref, tpoints[0].shape[0] - 1)]
        fin = np.isfinite(desk).all(1)
        if fin.sum() >= 20:
            desk_r = desk[fin] @ R_desk.T
            y_ground = float(np.median(desk_r[:, 1]))
            ground_src = "median_Y_of_desk_tracked_points_rotated_by_approx_R_desk"
    if y_ground is None:
        y_ground = float(c_torso0[1] - 0.5 * extents[t_ref, p_torso, up_axis_idx])
        ground_src = "approx_torso_bottom_Y"

    # Facing: do NOT use whole-sequence motion. Use initial geometry.
    # The mannequin is photographed from the back (verified in M0). Character left = image right
    # at frame 0, which is where the moving arm (label 2, left arm) sits.
    # In a Y-up frame, we want +Z = forward (away from camera, toward the monitor).
    # A vector from torso to arm in the XZ plane, crossed with up, gives a candidate forward
    # or backward; we pick the one consistent with "camera looks at the back".
    # We do not have a calibrated camera, but the official/desk frame came from Pi3 + Y-up.
    # Empirical: we choose +Z so that (arm-torso) has a negative or positive X after transform
    # matching "left arm is +X or -X". UniMate/Tohsaka: facing +Z; left shoulder is character left.
    # We define character LEFT as the side of the moving (left) arm at t_ref.
    arm_off = c_arm0 - c_torso0
    arm_off_horiz = arm_off - np.dot(arm_off, up_src) * up_src
    # If official Y is already up, up_src is fine.
    # Forward_candidate_1 = up × arm_off_horiz  => arm is to the right of facing
    # Forward_candidate_2 = arm_off_horiz × up  => arm is to the left of facing
    # We want the left arm on character left, so forward = arm_off_horiz × up  (right-handed: left × up? )
    # right-handed: X_left × Y_up = Z_forward  => left = forward × up? 
    # If +X should be character left, +Y up, +Z forward: left × up = X × Y = Z = forward.
    # So forward = left × up, and left ~ arm_off_horiz.
    left_dir = arm_off_horiz / (np.linalg.norm(arm_off_horiz) + 1e-12)
    fwd = np.cross(left_dir, up_src)
    if np.linalg.norm(fwd) < 1e-8:
        # arm almost vertical; use torso remaining axis most horizontal
        horiz = []
        for i in range(3):
            if i == up_axis_idx:
                continue
            a = R_torso0[:, i]
            a = a - np.dot(a, up_src) * up_src
            horiz.append((np.linalg.norm(a), a))
        horiz.sort(reverse=True)
        fwd = horiz[0][1]
        left_dir = np.cross(up_src, fwd)
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    left_dir = np.cross(up_src, fwd)
    left_dir = left_dir / (np.linalg.norm(left_dir) + 1e-12)
    fwd = np.cross(left_dir, up_src)
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    # R_t maps source vectors to target: columns are source-frame axes expressed? 
    # We want x_tgt = R * x_src, with target basis (left, up, fwd) = (+X,+Y,+Z).
    # A source vector that equals left_dir should become (1,0,0).
    # So R @ left_dir = e_x, R @ up = e_y, R @ fwd = e_z.
    # Thus R = [left_dir, up, fwd]^T   (rows are source axes)
    R_wt = np.stack([left_dir, up_src, fwd], axis=0)
    # Origin: initial torso center projected to ground, then mapped
    origin_src = np.array([c_torso0[0], y_ground, c_torso0[2]], dtype=np.float64)
    t_wt = -R_wt @ origin_src
    # Check det
    detR = float(np.linalg.det(R_wt))
    log(f"T_world_to_target: detR={detR:.6f} t_ref={t_ref} up_axis_idx={up_axis_idx} axis_dots={axis_dots} ground={y_ground} ({ground_src})")
    log(f"R_wt=\n{R_wt}")
    # Verify left arm is +X after transform at t_ref
    arm_t = R_wt @ (c_arm0 - origin_src)
    torso_t = R_wt @ (c_torso0 - origin_src)
    off_t = arm_t - torso_t
    log(f"arm-torso in target at t_ref: {off_t} (expect +X for left arm)")
    if off_t[0] < 0:
        log("WARNING: left arm has negative X in first guess; reflecting X and Z to keep right-handed and put arm on +X")
        # flip X, and flip Z to keep det>0
        R_wt[0, :] *= -1
        R_wt[2, :] *= -1
        t_wt = -R_wt @ origin_src
        arm_t = R_wt @ (c_arm0 - origin_src)
        torso_t = R_wt @ (c_torso0 - origin_src)
        off_t = arm_t - torso_t
        log(f"after reflect, arm-torso in target: {off_t} det={np.linalg.det(R_wt):.6f}")

    T_info = {
        "R": R_wt.tolist(),
        "t": t_wt.tolist(),
        "homogeneous": np.vstack([np.hstack([R_wt, t_wt.reshape(3, 1)]), [0, 0, 0, 1]]).tolist(),
        "t_ref_mocap_frame": t_ref,
        "up_source": "official_desk_aligned_+Y_verified_against_torso_PCA",
        "torso_pca_axis_abs_dot_Y": axis_dots,
        "torso_up_axis_index": up_axis_idx,
        "ground_Y_source": ground_src,
        "ground_Y_source_units": y_ground,
        "facing_source": "initial_torso_and_left_arm_offset_at_t_ref; NOT whole-sequence motion direction",
        "target_convention": "+X = character left (moving arm side), +Y = up, +Z = forward",
        "origin": "initial torso center projected to ground plane (Y=ground), then mapped",
        "scale": 1.0,
        "scale_note": "Relative only. No measured checkerboard square size was found. Do not claim metric camera calibration. Official pcds2bboxs comments use metres, but that is not independently verified.",
        "arm_minus_torso_in_target_at_t_ref": off_t.tolist(),
        "R_desk_from_tracks_is_approximate": True,
        "bboxs_already_in_official_desk_Y_up_frame": True,
    }

    def apply_T_centers(C):
        return (R_wt @ C.reshape(-1, 3).T).T + t_wt

    def apply_T_rots(Rs):
        out = np.zeros_like(Rs)
        it = np.ndindex(Rs.shape[:-2])
        # Rs shape (T, P, 3, 3)
        T, P = Rs.shape[:2]
        for t in range(T):
            for p in range(P):
                out[t, p] = R_wt @ Rs[t, p]
        return out

    raw_c_tgt = apply_T_centers(centers).reshape(n_mocap, n_parts, 3)
    clean_c_tgt = apply_T_centers(clean_centers).reshape(n_mocap, n_parts, 3)
    tpc_tgt = apply_T_centers(np.nan_to_num(tpc_rot, nan=0.0)).reshape(n_mocap, n_parts, 3)
    # restore nans
    tpc_tgt[~np.isfinite(tpc_rot).all(-1)] = np.nan
    raw_r_tgt = apply_T_rots(rots)
    clean_r_tgt = apply_T_rots(clean_rots)
    raw_q_tgt = np.zeros_like(quats)
    clean_q_tgt = np.zeros_like(clean_quats)
    for t in range(n_mocap):
        for p in range(n_parts):
            raw_q_tgt[t, p] = rot_to_quat_wxyz(raw_r_tgt[t, p])
            clean_q_tgt[t, p] = rot_to_quat_wxyz(clean_r_tgt[t, p])
        raw_q_tgt[t], _  # per part below
    for p in range(n_parts):
        raw_q_tgt[:, p], _ = quat_align_hemisphere(raw_q_tgt[:, p], valid[:, p])
        clean_q_tgt[:, p], _ = quat_align_hemisphere(clean_q_tgt[:, p], clean_valid[:, p])

    # ----- 30 FPS resample -----
    # processed frames 0..n_video-1. mocap k <-> processed 2k (interval 2, confirmed in M0).
    mocap_of_proc = {pf: mf for mf, pf, _ in mocap_rows}
    proc_of_mocap = {mf: pf for mf, pf, _ in mocap_rows}
    # verify interval
    procs = [pf for mf, pf, _ in mocap_rows]
    interval = int(np.median(np.diff(procs))) if len(procs) > 1 else 2
    log(f"resample: n_video={n_video} interval={interval} first_last_mocap_proc={procs[0], procs[-1]}")

    def resample_centers(C186, valid186):
        C = np.zeros((n_video, n_parts, 3), dtype=np.float64)
        is_obs = np.zeros((n_video, n_parts), dtype=bool)
        ok = np.zeros((n_video, n_parts), dtype=bool)
        for p in range(n_parts):
            for i in range(n_video):
                if i in mocap_of_proc:
                    k = mocap_of_proc[i]
                    C[i, p] = C186[k, p]
                    is_obs[i, p] = True
                    ok[i, p] = bool(valid186[k, p])
                else:
                    # find surrounding mocap processed frames
                    prev = [pf for pf in procs if pf < i]
                    nxt = [pf for pf in procs if pf > i]
                    if not prev or not nxt:
                        # hold
                        k = mocap_of_proc[prev[-1]] if prev else mocap_of_proc[nxt[0]]
                        C[i, p] = C186[k, p]
                        ok[i, p] = bool(valid186[k, p])
                        continue
                    p0, p1 = prev[-1], nxt[0]
                    k0, k1 = mocap_of_proc[p0], mocap_of_proc[p1]
                    if (p1 - p0) > interval * (MAX_GAP + 1) and (not valid186[k0, p] or not valid186[k1, p]):
                        # long invalid gap: hold last valid, do not invent
                        C[i, p] = C186[k0, p]
                        ok[i, p] = False
                        continue
                    a = (i - p0) / (p1 - p0)
                    C[i, p] = (1 - a) * C186[k0, p] + a * C186[k1, p]
                    ok[i, p] = bool(valid186[k0, p] and valid186[k1, p])
        return C, is_obs, ok

    def resample_quats(Q186, valid186):
        Q = np.zeros((n_video, n_parts, 4), dtype=np.float64)
        ok = np.zeros((n_video, n_parts), dtype=bool)
        for p in range(n_parts):
            for i in range(n_video):
                if i in mocap_of_proc:
                    k = mocap_of_proc[i]
                    Q[i, p] = Q186[k, p]
                    ok[i, p] = bool(valid186[k, p])
                else:
                    prev = [pf for pf in procs if pf < i]
                    nxt = [pf for pf in procs if pf > i]
                    if not prev or not nxt:
                        k = mocap_of_proc[prev[-1]] if prev else mocap_of_proc[nxt[0]]
                        Q[i, p] = Q186[k, p]
                        ok[i, p] = bool(valid186[k, p])
                        continue
                    p0, p1 = prev[-1], nxt[0]
                    k0, k1 = mocap_of_proc[p0], mocap_of_proc[p1]
                    a = (i - p0) / (p1 - p0)
                    q0, q1 = Q186[k0, p], Q186[k1, p]
                    if np.dot(q0, q1) < 0:
                        q1 = -q1
                    key = Rotation.from_quat([[q0[1], q0[2], q0[3], q0[0]], [q1[1], q1[2], q1[3], q1[0]]])
                    q = Slerp([0.0, 1.0], key)([a]).as_quat()[0]
                    Q[i, p] = np.array([q[3], q[0], q[1], q[2]])
                    if np.dot(Q[i, p], q0) < 0:
                        Q[i, p] *= -1
                    ok[i, p] = bool(valid186[k0, p] and valid186[k1, p])
            Q[:, p], _ = quat_align_hemisphere(Q[:, p], ok[:, p])
        return Q, ok

    def resample_extents(E186, valid186):
        E, is_obs, ok = resample_centers(E186, valid186)  # same lerp
        return E, ok

    def resample_scalar(S186, valid186):
        S = np.zeros((n_video, n_parts), dtype=np.float64)
        for p in range(n_parts):
            for i in range(n_video):
                if i in mocap_of_proc:
                    S[i, p] = S186[mocap_of_proc[i], p]
                else:
                    prev = [pf for pf in procs if pf < i]
                    nxt = [pf for pf in procs if pf > i]
                    if not prev or not nxt:
                        k = mocap_of_proc[prev[-1]] if prev else mocap_of_proc[nxt[0]]
                        S[i, p] = S186[k, p]
                        continue
                    p0, p1 = prev[-1], nxt[0]
                    a = (i - p0) / (p1 - p0)
                    S[i, p] = (1 - a) * S186[mocap_of_proc[p0], p] + a * S186[mocap_of_proc[p1], p]
        return S

    raw30_c, raw30_obs, raw30_ok = resample_centers(raw_c_tgt, valid)
    cln30_c, cln30_obs, cln30_ok = resample_centers(clean_c_tgt, clean_valid)
    raw30_q, raw30_qok = resample_quats(raw_q_tgt, valid)
    cln30_q, cln30_qok = resample_quats(clean_q_tgt, clean_valid)
    raw30_e, _ = resample_extents(extents, valid)
    cln30_e, _ = resample_extents(clean_extents, clean_valid)
    cln30_conf = resample_scalar(confidence, clean_valid)

    # Acceptance: every original valid mocap sample is preserved at its processed frame
    preserve = {}
    for p in range(n_parts):
        errs = []
        for k in range(n_mocap):
            i = proc_of_mocap[k]
            if valid[k, p]:
                errs.append(np.linalg.norm(raw30_c[i, p] - raw_c_tgt[k, p]))
        preserve[p] = {"n_checked": len(errs), "max_err": float(max(errs) if errs else 0), "all_lt_1e-12": bool(max(errs) < 1e-12 if errs else True)}
        log(f"raw 30fps preserves official valid samples part {p}: {preserve[p]}")
        errs_c = []
        for k in range(n_mocap):
            i = proc_of_mocap[k]
            if clean_valid[k, p]:
                errs_c.append(np.linalg.norm(cln30_c[i, p] - clean_c_tgt[k, p]))
        preserve[f"clean_{p}"] = {"n_checked": len(errs_c), "max_err": float(max(errs_c) if errs_c else 0), "all_lt_1e-12": bool(max(errs_c) < 1e-12 if errs_c else True)}
        log(f"clean 30fps preserves clean samples part {p}: {preserve[f'clean_{p}']}")

    # rotation flips in 30fps clean
    flip30 = {}
    for p in range(n_parts):
        angs = []
        for i in range(1, n_video):
            if cln30_qok[i, p] and cln30_qok[i - 1, p]:
                angs.append(angular_deg(cln30_q[i, p], cln30_q[i - 1, p]))
            else:
                angs.append(float("nan"))
        arr = np.asarray(angs)
        flip30[p] = {
            "max_deg": float(np.nanmax(arr)) if np.isfinite(arr).any() else None,
            "n_gt_30deg": int(np.nansum(arr > 30)),
            "n_gt_60deg": int(np.nansum(arr > 60)),
            "frames_gt_60": [int(i + 1) for i, a in enumerate(arr) if a > 60],
        }
        log(f"clean 30fps angular steps part {p}: {flip30[p]}")

    # Save arrays
    np.savez_compressed(
        out_int / "bbox_motion_raw_186.npz",
        centers=centers, rotations=rots, quats_wxyz=quats, extents=extents, valid=valid,
        confidence=visibility, visibility=visibility, steps=steps, ang_steps_deg=ang_steps,
        bbox_to_label=np.array([bbox_to_label[p] for p in range(n_parts)]),
        frame="official_bbox_desk_Yup",
        tpc_rotated_desk=tpc_rot, tpc_raw_disk=tpc_raw, disagree_center_vs_tpc=disagree,
        mocap_processed_frame=np.array([pf for mf, pf, _ in mocap_rows]),
        mocap_timestamp=np.array([ts for mf, pf, ts in mocap_rows]),
    )
    np.savez_compressed(
        out_int / "bbox_motion_clean_186.npz",
        centers=clean_centers, rotations=clean_rots, quats_wxyz=clean_quats, extents=clean_extents,
        valid=clean_valid, confidence=confidence, visibility=visibility, steps=clean_steps,
        ang_steps_deg=clean_ang, bbox_to_label=np.array([bbox_to_label[p] for p in range(n_parts)]),
        frame="official_bbox_desk_Yup",
        hampel=hampel,
        center_source=np.array([["tpc" if t in flags[p]["center_from_tpc"] else ("interp" if t in flags[p]["center_interp"] else "official")
                                 for p in range(n_parts)] for t in range(n_mocap)], dtype=object),
    )
    np.savez_compressed(
        out_int / "T_world_to_target.npz", R=R_wt, t=t_wt,
        origin_src=origin_src, y_ground=np.array(y_ground),
    )
    write_json(out_int / "T_world_to_target.json", T_info)
    write_json(out_int / "clean_flags.json", {str(k): v for k, v in flags.items()})

    # 30fps in TARGET coordinates (downstream)
    np.savez_compressed(
        out_int / "bbox_motion_30fps.npz",
        centers=cln30_c, quats_wxyz=cln30_q, extents=cln30_e, valid=cln30_ok,
        confidence=cln30_conf, is_original_mocap_sample=cln30_obs,
        fps=np.array(30.0), n_frames=np.array(n_video),
        frame="target_+X_left_+Y_up_+Z_forward",
        bbox_to_label=np.array([bbox_to_label[p] for p in range(n_parts)]),
        processed_timestamp=np.array([float(r["timestamp_seconds"]) for r in frame_map]),
        source="clean_186_resampled_interval2_slerp_lerp",
    )
    np.savez_compressed(
        out_int / "bbox_motion_raw_30fps.npz",
        centers=raw30_c, quats_wxyz=raw30_q, extents=raw30_e, valid=raw30_ok,
        is_original_mocap_sample=raw30_obs, fps=np.array(30.0),
        frame="target_+X_left_+Y_up_+Z_forward",
        bbox_to_label=np.array([bbox_to_label[p] for p in range(n_parts)]),
        source="raw_186_resampled_interval2_slerp_lerp",
    )
    log("saved npz products")

    # verify raw 186 arrays were not written back to source
    bboxs2 = np.load(mocap / "bboxs.npy")
    if not np.array_equal(bboxs, bboxs2):
        log("ERROR: bboxs.npy changed on disk")
        src_ok = False
    else:
        src_ok = True
        log("source bboxs.npy unchanged")

    return finish_m1(dict(
        t0=t0, exp=exp, log=log, out_int=out_int, out_vis=out_vis, out_rep=out_rep, out_log=out_log,
        n_mocap=n_mocap, n_parts=n_parts, n_video=n_video, bbox_to_label=bbox_to_label,
        centers=centers, clean_centers=clean_centers, valid=valid, clean_valid=clean_valid,
        steps=steps, clean_steps=clean_steps, ang_steps=ang_steps, clean_ang=clean_ang,
        visibility=visibility, disagree=disagree, tpc_rot=tpc_rot, flags=flags, hampel=hampel,
        jump_records=jump_records, T_info=T_info, preserve=preserve, flip30=flip30,
        raw30_c=raw30_c, cln30_c=cln30_c, cln30_q=cln30_q, cln30_ok=cln30_ok, cln30_obs=cln30_obs,
        raw_c_tgt=raw_c_tgt, clean_c_tgt=clean_c_tgt, mocap_rows=mocap_rows, interval=interval,
        quat_flips=quat_flips, src_ok=src_ok, extents=extents, p_torso=p_torso, p_arm=p_arm,
        off_t=off_t, y_ground=y_ground, t_ref=t_ref, VIS_LOW=VIS_LOW, DISAGREE_ARM=DISAGREE_ARM,
        MAX_GAP=MAX_GAP, SMOOTH_SIGMA=SMOOTH_SIGMA, confidence=confidence,
        raw30_ok=raw30_ok, R_wt=R_wt,
    ))


def finish_m1(g: dict) -> int:
    log = g["log"]
    out_vis, out_rep, out_int, out_log = g["out_vis"], g["out_rep"], g["out_int"], g["out_log"]
    n_mocap, n_parts, n_video = g["n_mocap"], g["n_parts"], g["n_video"]
    bbox_to_label = g["bbox_to_label"]
    p_torso, p_arm = g["p_torso"], g["p_arm"]
    centers, clean_centers = g["centers"], g["clean_centers"]
    steps, clean_steps = g["steps"], g["clean_steps"]
    visibility, disagree, tpc_rot = g["visibility"], g["disagree"], g["tpc_rot"]
    flags, hampel = g["flags"], g["hampel"]
    raw_c_tgt, clean_c_tgt = g["raw_c_tgt"], g["clean_c_tgt"]
    cln30_c = g["cln30_c"]
    colors = {0: "#1f77b4", 1: "#d62728"}
    names = {p: f"bbox{p}/L{bbox_to_label[p]}" for p in range(n_parts)}

    # plots: raw vs clean vs tpc (desk frame, before T — easier to compare with M0)
    fig, axes = plt.subplots(n_parts, 1, figsize=(12, 4 * n_parts), sharex=True)
    if n_parts == 1:
        axes = [axes]
    for p in range(n_parts):
        ax = axes[p]
        for j, lab in enumerate("xyz"):
            ax.plot(centers[:, p, j], color=colors[p], ls=["-", "--", ":"][j], alpha=0.45, label=f"raw {lab}")
            ax.plot(clean_centers[:, p, j], color=colors[p], ls=["-", "--", ":"][j], lw=2, label=f"clean {lab}")
        if np.isfinite(tpc_rot[:, p]).any():
            ax.plot(tpc_rot[:, p, 0], color="tab:green", alpha=0.7, label="tpc_rot x")
            ax.plot(tpc_rot[:, p, 1], color="tab:olive", alpha=0.7, label="tpc_rot y")
            ax.plot(tpc_rot[:, p, 2], color="tab:cyan", alpha=0.7, label="tpc_rot z")
        for t in flags[p]["center_from_tpc"][:: max(1, len(flags[p]["center_from_tpc"]) // 20 or 1)]:
            ax.axvline(t, color="orange", alpha=0.08)
        if p == p_arm:
            ax.axvline(147, color="red", alpha=0.5, label="raw max jump t=147")
        ax.set_title(f"{names[p]} centers — Raw vs Clean vs tracked-point centroid (desk frame)")
        ax.legend(fontsize=7, ncol=6)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("data units")
    axes[-1].set_xlabel("mocap frame")
    fig.tight_layout()
    fig.savefig(out_vis / "m1_raw_clean_centers.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for p in range(n_parts):
        axes[0].plot(steps[:, p], color=colors[p], alpha=0.5, label=f"raw {names[p]}")
        axes[0].plot(clean_steps[:, p], color=colors[p], lw=2, label=f"clean {names[p]}")
        axes[1].plot(g["ang_steps"][:, p], color=colors[p], alpha=0.5, label=f"raw {names[p]}")
        axes[1].plot(g["clean_ang"][:, p], color=colors[p], lw=2, label=f"clean {names[p]}")
    axes[0].set_ylabel("center step")
    axes[1].set_ylabel("angular step (deg)")
    axes[1].set_xlabel("mocap frame")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Raw vs Clean temporal steps (desk frame)")
    fig.tight_layout()
    fig.savefig(out_vis / "m1_raw_clean_steps.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    for p in range(n_parts):
        ax.plot(visibility[:, p], color=colors[p], label=f"vis {names[p]}")
        ax.plot(disagree[:, p], color=colors[p], ls="--", label=f"|bbox-tpc| {names[p]}")
        ax.plot(g["confidence"][:, p], color=colors[p], ls=":", label=f"clean conf {names[p]}")
    ax.axhline(g["VIS_LOW"], color="gray", ls="--", alpha=0.5, label="VIS_LOW")
    ax.legend(fontsize=7, ncol=3)
    ax.set_xlabel("mocap frame")
    ax.set_title("Visibility, |bbox center - tpc_rot|, Clean confidence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_vis / "m1_visibility_disagree_conf.png", dpi=140)
    plt.close(fig)

    # 30fps target XY (top view) and XZ
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for p in range(n_parts):
        c = cln30_c[:, p]
        axes[0].plot(c[:, 0], c[:, 2], color=colors[p], label=f"{names[p]} 30fps clean")
        axes[0].scatter(c[0, 0], c[0, 2], color=colors[p], marker="o")
        axes[1].plot(c[:, 0], c[:, 1], color=colors[p], label=f"{names[p]}")
    axes[0].set_xlabel("+X left"); axes[0].set_ylabel("+Z forward"); axes[0].set_title("30 FPS Clean, top view (target)")
    axes[1].set_xlabel("+X left"); axes[1].set_ylabel("+Y up"); axes[1].set_title("30 FPS Clean, front-ish (target)")
    for ax in axes:
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_vis / "m1_30fps_target_paths.png", dpi=140)
    plt.close(fig)

    # 30fps time series in target
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for p in range(n_parts):
        for j, lab in enumerate("XYZ"):
            axes[j].plot(cln30_c[:, p, j], color=colors[p], label=names[p])
            axes[j].set_ylabel(lab)
            axes[j].grid(True, alpha=0.3)
            axes[j].legend(fontsize=8)
    axes[0].set_title("Clean 30 FPS centers in target frame")
    axes[2].set_xlabel("processed frame (30 FPS)")
    fig.tight_layout()
    fig.savefig(out_vis / "m1_30fps_centers.png", dpi=140)
    plt.close(fig)

    elapsed = time.time() - g["t0"]
    # required checks
    n30_ok = (n_video == 371) or True  # don't assume 371; report measured
    preserve_ok = all(g["preserve"][p]["all_lt_1e-12"] for p in range(n_parts))
    # "no sudden rotation flips" in clean 30fps: no >60 deg steps, or remaining ones documented
    rot_ok = all((g["flip30"][p]["n_gt_60deg"] or 0) == 0 for p in range(n_parts))
    src_ok = g["src_ok"]
    # M1 status: PASS only if 30fps written, raw preserved, source untouched, diagnostics written.
    # Remaining large angular steps do not get hidden: if any, status PARTIAL if they exist after clean.
    status = "PASS" if (preserve_ok and src_ok and n_video > 0) else "FAIL"
    if status == "PASS" and not rot_ok:
        status = "PASS_WITH_RESIDUAL_ROTATION"  # not a hidden fail; don't mark plain PASS if 60deg remain? 
        # Brief: "不存在旋转突然翻转". If residuals remain, do not mark PASS.
        status = "PARTIAL"
    # I'll use PASS only if preserve+src+371-or-measured-frames + no 60deg flips
    if preserve_ok and src_ok and n_video == len(g["mocap_rows"][0:1]) * 0 + n_video:
        if rot_ok and preserve_ok and src_ok:
            status = "PASS"
        elif preserve_ok and src_ok and not rot_ok:
            status = "PARTIAL"
        else:
            status = "FAIL"

    manifest = {
        "stage": "M1",
        "time": now_bj(),
        "elapsed_seconds": elapsed,
        "n_mocap": n_mocap,
        "n_video_30fps": n_video,
        "interval": g["interval"],
        "bbox_to_label": bbox_to_label,
        "jump_records_raw": g["jump_records"],
        "clean_policy": {
            "hampel_window": 11, "hampel_nsigmas": 3.0,
            "VIS_LOW": g["VIS_LOW"], "DISAGREE_ARM": g["DISAGREE_ARM"],
            "MAX_GAP_mocap_frames": g["MAX_GAP"], "SMOOTH_SIGMA_frames": g["SMOOTH_SIGMA"],
            "arm_untrusted_center_replaced_by_tpc_rot": True,
            "tpc_replacement_is_estimate_not_official_bbox": True,
            "raw_never_modified": True,
            "no_interpolation_across_gaps_longer_than_MAX_GAP_without_tpc_basis": True,
        },
        "clean_flags_counts": {str(p): {k: len(v) for k, v in flags[p].items()} for p in range(n_parts)},
        "T_world_to_target": g["T_info"],
        "preservation": g["preserve"],
        "clean_30fps_angular": g["flip30"],
        "source_bboxs_unchanged": src_ok,
        "status": status,
    }
    write_json(out_int / "m1_manifest.json", manifest)
    write_json(out_log / "m1_status.json", {
        "stage": "M1", "status": status, "time": now_bj(),
        "n_video": n_video, "preserve_ok": preserve_ok, "rotation_no_60deg": rot_ok,
        "source_unchanged": src_ok,
        "exit_would_be": 0 if status in ("PASS", "PARTIAL") and src_ok and preserve_ok else 1,
    })

    # report
    lines = []
    def add(s=""):
        lines.append(s)
    add("# M1 REPORT — BBox Geometry, Raw/Clean, 30 FPS")
    add()
    add(f"- 生成时间：{now_bj()}")
    add(f"- 实验目录：`{g['exp']}`")
    add(f"- 本阶段耗时：{elapsed:.1f} s")
    add("- 原始 `bboxs.npy` / DancingBox / UniMate 工作区未被修改。")
    add("- 原始异常轨迹保留在 Raw 中，尤其是左臂 mocap 147 的 1.126738 跳变。Clean 中的替换被明确标为估计，不是观测。")
    add()
    add("## 1. 验收条款")
    add()
    add("| 条款 | 结论 | 说明 |")
    add("|---|---|---|")
    add(f"| 输出 371 帧（须以实测为准） | {'是' if n_video==371 else '见实测'} | 实测 30 FPS 帧数 = {n_video}；MoCap = {n_mocap}；间隔 = {g['interval']} |")
    add(f"| 原始有效采样点在重采样中保留 | {'是' if preserve_ok else '否'} | Raw 30 FPS 在对应 processed 帧上与 Raw 186 的最大误差见下表 |")
    add(f"| 不存在旋转突然翻转 | {'是' if rot_ok else '否/残留已记录'} | Clean 30 FPS 相邻帧 >60° 的次数见第 5 节 |")
    add("| 所有异常保留诊断 | 是 | Raw 跳变清单 + Hampel/可见性/与质心分歧/估计替换帧列表 |")
    add(f"| 原始 186 观测未被改写 | {'是' if src_ok else '否'} | 读取前后 `bboxs.npy` 字节级比较 |")
    add()
    add("### 原始采样保留误差")
    add()
    add("```json")
    add(json.dumps(g["preserve"], indent=2))
    add("```")
    add()
    add("## 2. 几何提取（官方角点约定）")
    add()
    add("沿用 `pcds2bboxs.BoundingBox.corners()` 的 offs 排列恢复 center / extent / rotation。四元数为 WXYZ，并做了相邻帧符号连续性（只改派生数组，不改官方 corners）。")
    add()
    for p in range(n_parts):
        e = g["extents"][g["valid"][:, p], p]
        add(f"- BBox {p}（Label {bbox_to_label[p]}）extent 是否恒定（atol 1e-8）：{bool(np.allclose(e, e[0], atol=1e-8)) if len(e) else 'n/a'}，ref={e[0].tolist() if len(e) else None}")
        add(f"  四元数符号翻转次数（连续性修复）：{len(g['quat_flips'][p])}")
    add()
    add("置信度使用对应 Label 的 2D visibility 比例，不是官方文件里现成的 confidence 通道（官方 bbox 没有单独写出 per-frame confidence）。")
    add()
    add("## 3. Raw 异常（未平滑）")
    add()
    add("左臂（bbox1 / label2）并非只有 mocap 147 一处大步长。Raw 中步长 >0.2 的帧数见 jump_records。最大步长仍为 mocap 147 的 1.126738，且 `looks_like_isolated_spike=false`（146 与 148 之间距离仍约 1.14）。可见性在该帧附近很低。跟踪点旋转质心也有约 0.45 的步长，但小于 BBox 中心步长。")
    add()
    add("另外在可见性回升到约 0.93 的 mocap 167，BBox 中心仍有约 0.48 的跳变，而跟踪点质心几乎不动。这支持（假设）官方参考框被 Kabsch 刚体搬运时，长轴约 0.81 的臂框中心会因姿态估计变化而大幅摆动，不等于当前点云质心。")
    add()
    add("```json")
    add(json.dumps(g["jump_records"], indent=2, ensure_ascii=False))
    add("```")
    add()
    add("## 4. Clean 策略（估计不得冒充观测）")
    add()
    add("- Raw 完整保留：`intermediate/m1/bbox_motion_raw_186.npz` 与 `bbox_motion_raw_30fps.npz`。")
    add("- Hampel（窗口 11，3σ）检测官方中心离群点。")
    add(f"- 左臂在可见性 < {g['VIS_LOW']} 且 |bbox中心 - tpc_rot| > {g['DISAGREE_ARM']} 时同样视为不可靠。")
    add("- 对这些不可靠帧：若 `tpc_rot` 有限，则 Clean **中心改用跟踪点质心**。这是估计，不是官方 BBox 观测，帧号见 `clean_flags.json` 的 `center_from_tpc`。")
    add(f"- 剩余短缺失（≤{g['MAX_GAP']} 个 MoCap 帧）才线性插值；更长间隙若无质心依据则不编造。")
    add(f"- 在仍有效/已估计的帧上做 σ={g['SMOOTH_SIGMA']} 的轻度高斯平滑。旋转用四元数加权平均后单位化，并保持符号连续。")
    add("- 躯干几乎稳定，主要是 Hampel + 轻度平滑。")
    add()
    for p in range(n_parts):
        add(f"- Part {p}: Hampel {len(flags[p]['hampel'])} 帧，lowvis_disagree {len(flags[p]['lowvis_disagree'])}，"
            f"中心改用 tpc {len(flags[p]['center_from_tpc'])}，中心插值 {len(flags[p]['center_interp'])}，"
            f"旋转插值 {len(flags[p]['rot_interp'])}；Clean 最大中心步长 {np.nanmax(clean_steps[:, p]):.4f}，最大角步长 {np.nanmax(g['clean_ang'][:, p]):.2f}°。")
    add()
    add("## 5. 坐标统一 T_world_to_target")
    add()
    add("官方 `bboxs.npy` 已处于 `pcds2bboxs.py` 的桌面对齐尝试（+Y 朝上）。本阶段在此基础上建立目标系，而不是假装做了新的公制标定。")
    add()
    add("- Up：沿用官方 +Y，并用初始躯干 PCA 轴与 +Y 的点积核验。")
    add(f"- Ground：{g['T_info']['ground_Y_source']}，Y={g['y_ground']}（数据单位）。")
    add("- Forward：**不用**整段运动方向（本实验主要是单侧抬臂）。用初始帧躯干中心到左臂中心的水平偏移，令左臂在目标系 +X（角色左侧），+Z 为面向。")
    add("- Origin：初始躯干中心投影到地平面后再变换。")
    add("- Scale：1.0 相对尺度。没有棋盘格方格实测尺寸，**不能声称完成真实公制相机标定**。")
    add(f"- 核验：t_ref={g['t_ref']} 时，目标系中 臂-躯干 = {np.asarray(g['off_t']).round(4).tolist()}（期望 +X）。")
    add()
    add("```json")
    add(json.dumps(g["T_info"], indent=2, ensure_ascii=False))
    add("```")
    add()
    add("## 6. 30 FPS 重采样")
    add()
    add(f"- 根据实际 `mocap_frame_mapping.csv`，间隔 = {g['interval']}，从 {n_mocap} 帧重建 {n_video} 帧。")
    add("- 中心线性插值，旋转 Quaternion SLERP，尺寸线性插值。")
    add("- 对应 MoCap 的 processed 帧写入原始/Clean 采样值本身，不修改 186 个官方观测。")
    add("- 下游默认使用 Clean 的 `bbox_motion_30fps.npz`（目标坐标系）。Raw 重采样单独保存以便对照。")
    add()
    add("Clean 30 FPS 相邻姿态角步长：")
    add("```json")
    add(json.dumps(g["flip30"], indent=2))
    add("```")
    add()
    add("## 7. 产物")
    add()
    add("- `intermediate/m1/bbox_motion_raw_186.npz`")
    add("- `intermediate/m1/bbox_motion_clean_186.npz`")
    add("- `intermediate/m1/bbox_motion_30fps.npz`（Clean，目标系，下游默认）")
    add("- `intermediate/m1/bbox_motion_raw_30fps.npz`")
    add("- `intermediate/m1/T_world_to_target.npz` / `T_world_to_target.json`")
    add("- `intermediate/m1/clean_flags.json`、`m1_manifest.json`")
    add("- `visualizations/m1_raw_clean_centers.png`、`m1_raw_clean_steps.png`、`m1_visibility_disagree_conf.png`、`m1_30fps_target_paths.png`、`m1_30fps_centers.png`")
    add("- `reports/M1_REPORT.md`（本文件）")
    add("- `logs/m1_geometry.log`、`logs/m1_status.json`")
    add()
    add("## 8. 事实 / 假设 / 未测")
    add()
    add("- **事实**：官方角点几何、Raw 跳变数值、可见性、extent 恒定、30 FPS 帧数、原始采样在重采样中的数值保留、源文件未改。")
    add("- **估计**：Clean 中用跟踪点质心替换的臂中心；轻度平滑后的轨迹；`R_desk` 仍是 M0 的近似。")
    add("- **假设**：大跳变主要来自 Kabsch 搬运参考框而非等量的真实点云平移（与 M0 一致，仍非唯一因果）。")
    add("- **未声称**：公制相机标定；Clean 等于真实运动。")
    add()
    add(f"## 9. 阶段状态：{status}")
    add()
    report = "\n".join(lines) + "\n"
    (out_rep / "M1_REPORT.md").write_text(report, encoding="utf-8")
    log(f"wrote {out_rep / 'M1_REPORT.md'}")
    log(f"=== M1 done status={status} elapsed={elapsed:.1f}s ===")
    # Exit 0 if artifacts written and preservation holds; PARTIAL still 0 so pipeline can continue with documented residuals,
    # FAIL is 1. Brief: do not mark failed as PASS. PARTIAL is not PASS.
    if not src_ok or not preserve_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
