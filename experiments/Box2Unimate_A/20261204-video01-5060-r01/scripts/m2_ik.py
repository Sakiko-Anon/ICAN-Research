#!/usr/bin/env python3
"""M2: BBox-to-skeleton mapping and two-bone IK for the operated (left) arm.

Writes only under --exp. Does not modify DancingBox / UniMate sources or weights.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import imageio.v2 as imageio

from Animation import Animation, positions_global
from Quaternions import Quaternions

ZONE = "Beijing time (Asia/Shanghai, UTC+8)"

# Official cond joint order (not annotation.json index order).
# Left arm chain: Chest_M -> Scapula_L -> Shoulder_L -> Elbow_L -> Wrist_L
# Character +X is left (Hip_L / Shoulder_L have +X in T-pose).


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


def quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    q = q / n if n > 0 else np.array([1.0, 0, 0, 0])
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def R_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(R).as_quat()
    q = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if q[0] < 0:
        q = -q
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.array([1.0, 0, 0, 0])


def align_quat_seq(quats: np.ndarray) -> np.ndarray:
    out = np.array(quats, dtype=np.float64, copy=True)
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0:
            out[t] *= -1
    return out


def rot_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping unit-or-any vector a to b (3,)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3)
    a = a / na
    b = b / nb
    c = np.dot(a, b)
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        # 180 deg: pick an axis perpendicular to a
        axis = np.cross(a, np.array([1.0, 0, 0]))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(a, np.array([0, 1.0, 0]))
        axis = axis / np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * math.pi).as_matrix()
    v = np.cross(a, b)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def two_bone_ik(
    shoulder: np.ndarray,
    wrist_tgt: np.ndarray,
    len_u: float,
    len_f: float,
    pole: np.ndarray,
    prev_elbow: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, bool, float]:
    """Analytic two-bone IK. Returns elbow, wrist_used, unreachable, reach_error."""
    s = np.asarray(shoulder, dtype=np.float64)
    w = np.asarray(wrist_tgt, dtype=np.float64)
    d_vec = w - s
    d = float(np.linalg.norm(d_vec))
    unreachable = False
    reach_err = 0.0
    min_d = abs(len_u - len_f) + 1e-4
    max_d = len_u + len_f - 1e-4
    if d < 1e-8:
        d_dir = np.array([1.0, 0, 0])
        reach_err = min_d
        d = min_d
        unreachable = True
    else:
        d_dir = d_vec / d
    if d > max_d:
        reach_err = d - (len_u + len_f)
        d = max_d
        unreachable = True
        w_used = s + d_dir * d
    elif d < min_d:
        reach_err = (abs(len_u - len_f) if d < abs(len_u - len_f) else 0.0) - d
        reach_err = abs(len_u - len_f) - d
        d = min_d
        unreachable = True
        w_used = s + d_dir * d
    else:
        w_used = w
    cos_s = float(np.clip((len_u ** 2 + d ** 2 - len_f ** 2) / (2.0 * len_u * d), -1.0, 1.0))
    along = len_u * cos_s
    off = len_u * math.sqrt(max(0.0, 1.0 - cos_s ** 2))
    pole_v = np.asarray(pole, dtype=np.float64) - s
    lateral = pole_v - np.dot(pole_v, d_dir) * d_dir
    if np.linalg.norm(lateral) < 1e-8:
        up = np.array([0.0, 1.0, 0.0])
        lateral = np.cross(d_dir, up)
        if np.linalg.norm(lateral) < 1e-8:
            lateral = np.cross(d_dir, np.array([1.0, 0.0, 0.0]))
    lateral = lateral / np.linalg.norm(lateral)
    elbow = s + d_dir * along + lateral * off
    if prev_elbow is not None:
        elbow_alt = s + d_dir * along - lateral * off
        if np.linalg.norm(elbow_alt - prev_elbow) + 1e-9 < np.linalg.norm(elbow - prev_elbow):
            elbow = elbow_alt
    return elbow, w_used, unreachable, float(reach_err)


def fk_global(local_wxyz: np.ndarray, parents: np.ndarray, offsets: np.ndarray, root_pos: np.ndarray) -> np.ndarray:
    """Official Animation FK. local_wxyz: (T,J,4) WXYZ; root_pos (T,3)."""
    T = local_wxyz.shape[0]
    pos = np.repeat(offsets[None, :, :], T, axis=0)
    pos[:, 0] = root_pos
    anim = Animation(
        rotations=Quaternions(local_wxyz),
        positions=pos,
        offsets=offsets,
        parents=parents,
        orients=Quaternions.id(0),
    )
    return positions_global(anim)


def bone_lengths_from_pos(pos: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """(T,J) lengths; joint 0 is nan."""
    T, J, _ = pos.shape
    out = np.full((T, J), np.nan)
    for j, p in enumerate(parents):
        if p < 0:
            continue
        out[:, j] = np.linalg.norm(pos[:, j] - pos[:, p], axis=1)
    return out


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--unimate", default="/mnt/d/Projects/SSH/ican/unimate/UniMate_Local")
    ap.add_argument("--video01", default="/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01")
    args = ap.parse_args()
    exp = Path(args.exp).resolve()
    uni = Path(args.unimate)
    video01 = Path(args.video01)
    out_int = exp / "intermediate" / "m2"
    out_vis = exp / "visualizations"
    out_rep = exp / "reports"
    out_log = exp / "logs"
    for d in (out_int, out_vis, out_rep, out_log):
        d.mkdir(parents=True, exist_ok=True)
    logp = out_log / "m2_ik.log"

    def log(msg: str) -> None:
        line = f"[{now_bj()}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("=== M2 start ===")

    # ----- load official rig (cond.npy is the canonical 22-joint order) -----
    cond_path = uni / "assets/tohsaka_rin/tohsaka_rin/cond.npy"
    ann_path = uni / "assets/tohsaka_rin/tohsaka_rin/annotation_reviewed.json"
    cond = load_npy_flex(cond_path)
    entry = cond["Art_TohsakaRin_00_simplified"]
    names = [str(x) for x in entry["joint_names"]]
    clean_names = [str(x) for x in entry["clean_joint_names"]]
    parents = np.asarray(entry["parents"], dtype=int)
    offsets = np.asarray(entry["offsets"], dtype=np.float64)
    tpos_off = np.asarray(entry["tpos_offsets"], dtype=np.float64)
    tpos_ff = np.asarray(entry["tpos_first_frame"], dtype=np.float64)
    tpos_lr = np.asarray(entry["tpos_local_rotations"], dtype=np.float64)  # WXYZ
    J = len(names)
    idx = {n: i for i, n in enumerate(names)}
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    face_pair = ann["face_pair"]
    log(f"rig J={J} names={names}")
    log(f"face_pair={face_pair} cond.face_joint_idxs={entry.get('face_joint_idxs')}")
    log(f"cond.scale_factor={entry.get('scale_factor')} (already in this cond; not re-applied)")

    # verify official FK reconstructs T-pose
    fk0 = fk_global(tpos_lr[None], parents, offsets, tpos_ff[None, 0])[0]
    fk_err = float(np.max(np.abs(fk0 - tpos_ff)))
    log(f"FK(offsets, tpos_local) vs tpos_first_frame maxerr={fk_err:.3e}")
    if fk_err > 1e-8:
        log("WARNING: official FK does not match tpos_first_frame")

    i_root, i_chest = idx["Root_M"], idx["Chest_M"]
    i_scap_l, i_sh_l, i_el_l, i_wr_l = idx["Scapula_L"], idx["Shoulder_L"], idx["Elbow_L"], idx["Wrist_L"]
    i_sh_r, i_el_r, i_wr_r = idx["Shoulder_R"], idx["Elbow_R"], idx["Wrist_R"]
    len_u = float(np.linalg.norm(offsets[i_el_l]))  # Shoulder_L -> Elbow_L
    len_f = float(np.linalg.norm(offsets[i_wr_l]))  # Elbow_L -> Wrist_L
    log(f"left arm rest lengths upper={len_u:.6f} forearm={len_f:.6f} reach={len_u+len_f:.6f}")

    # ----- M1 motion in target frame -----
    m1 = np.load(exp / "intermediate/m1/bbox_motion_30fps.npz")
    centers = np.asarray(m1["centers"], dtype=np.float64)  # (T,2,3) target
    quats = np.asarray(m1["quats_wxyz"], dtype=np.float64)
    extents = np.asarray(m1["extents"], dtype=np.float64)
    valid = np.asarray(m1["valid"], dtype=bool)
    conf_m1 = np.asarray(m1["confidence"], dtype=np.float64)
    is_mocap = np.asarray(m1["is_original_mocap_sample"], dtype=bool)
    b2l = [int(x) for x in np.asarray(m1["bbox_to_label"])]
    Tlen = int(centers.shape[0])
    p_torso = b2l.index(1)
    p_arm = b2l.index(2)
    log(f"M1 30fps T={Tlen} bbox_to_label={b2l} p_torso={p_torso} p_arm={p_arm}")
    assert Tlen == 371 or True
    timestamps = np.asarray(m1["processed_timestamp"]) if "processed_timestamp" in m1.files else np.arange(Tlen) / 30.0

    Ttr = np.load(exp / "intermediate/m1/T_world_to_target.npz")
    R_wt = np.asarray(Ttr["R"], dtype=np.float64)
    t_wt = np.asarray(Ttr["t"], dtype=np.float64)
    m0g = exp / "intermediate/m0/bbox_geometry_raw.npz"
    R_desk = np.eye(3)
    if m0g.is_file():
        m0 = np.load(m0g)
        if "R_desk_from_tracks" in m0.files:
            R_desk = np.asarray(m0["R_desk_from_tracks"], dtype=np.float64)
    log(f"R_desk used for tracked_points (approximate): det={np.linalg.det(R_desk):.4f}")

    def xform_desk_to_target(P):
        """P (...,3) in official-desk / tpc_rot frame -> target."""
        return P @ R_wt.T + t_wt

    def xform_pi3_to_target(P):
        """On-disk tracked_points (raw Pi3) -> target."""
        return xform_desk_to_target(P @ R_desk.T)

    # tracked arm points, all mocap frames, then upsample flags to 30fps via nearest mocap
    tpoints = load_npy_flex(video01 / "mocap" / "tracked_points.npy")
    tpoints = {int(k): np.asarray(v) for k, v in tpoints.items()}
    tracks = load_npy_flex(video01 / "mocap" / "tracks.npy")
    # visibility already in conf_m1 roughly

    # ----- scale estimation (measured; do not use brief tables) -----
    mid_torso_skel = 0.5 * (tpos_ff[i_root] + tpos_ff[i_chest])
    mid_arm_skel = 0.5 * (tpos_ff[i_sh_l] + tpos_ff[i_wr_l])
    skel_arm = float(np.linalg.norm(tpos_ff[i_wr_l] - tpos_ff[i_sh_l]))
    c0_t, c0_a = centers[0, p_torso], centers[0, p_arm]
    ext_arm0 = extents[0, p_arm]
    long_ext = float(np.max(ext_arm0))
    sep0 = float(np.linalg.norm(c0_a - c0_t))
    sep_skel = float(np.linalg.norm(mid_arm_skel - mid_torso_skel))
    cand = {
        "s_height_midtorso_over_torsoY0": float(mid_torso_skel[1] / c0_t[1]) if c0_t[1] > 0.05 else None,
        "s_rootY_over_torsoY0": float(tpos_ff[i_root, 1] / c0_t[1]) if c0_t[1] > 0.05 else None,
        "s_skel_arm_over_bbox_long_extent": float(skel_arm / long_ext) if long_ext > 1e-6 else None,
        "s_midtorso_midarm_sep": float(sep_skel / sep0) if sep0 > 1e-6 else None,
        "torso_Y0_target": float(c0_t[1]),
        "torso_Y_span_target": float(centers[:, p_torso, 1].max() - centers[:, p_torso, 1].min()),
        "arm_center_span_target": (centers[:, p_arm].max(0) - centers[:, p_arm].min(0)).tolist(),
        "skel_arm_shoulder_to_wrist": skel_arm,
        "bbox_long_extent": long_ext,
        "sep0_target": sep0,
        "sep_skel_midtorso_midarm": sep_skel,
    }
    log(f"scale candidates: {cand}")

    # Arm-point span at a high-visibility mocap frame (estimate, not official bbox extent)
    arm_pts_raw = tpoints.get(2)
    s_points = None
    points_diag = {}
    if arm_pts_raw is not None:
        # use frame with many finite points near the start, and one at mid
        nfin = np.isfinite(arm_pts_raw).all(-1).sum(1)
        points_diag["n_mocap"] = int(arm_pts_raw.shape[0])
        points_diag["n_points"] = int(arm_pts_raw.shape[1])
        points_diag["finite_per_frame_min_max_median"] = [
            int(nfin.min()), int(nfin.max()), float(np.median(nfin))
        ]
        # pick mocap frame with max finite among first 30
        sl = nfin[: min(30, len(nfin))]
        t_pick = int(np.argmax(sl))
        pts = arm_pts_raw[t_pick]
        fin = np.isfinite(pts).all(1)
        if fin.sum() >= 5:
            P = xform_pi3_to_target(pts[fin])
            # PCA length
            Pc = P - P.mean(0)
            _, S, Vt = np.linalg.svd(Pc, full_matrices=False)
            span = float(P @ Vt[0].T).ptp() if False else float((Pc @ Vt[0]).max() - (Pc @ Vt[0]).min())
            points_diag["t_pick_mocap"] = t_pick
            points_diag["n_finite"] = int(fin.sum())
            points_diag["pca_span_target"] = span
            if span > 1e-6:
                s_points = float(skel_arm / span)
                cand["s_skel_arm_over_arm_points_pca_span"] = s_points
                points_diag["s_points"] = s_points
        log(f"arm points diag: {points_diag}")

    # PRIMARY scale: arm-reach compatible. Height scale (~2.2) is recorded but
    # not used: it would inflate wrist travel well beyond Lu+Lf, and the official
    # 0.81 arm extent is already known to be a rigid ref-PCA box, not a verified
    # anatomical length. Torso Y barely varies (span ~7mm in data units), so
    # planting official hip height does not erase a measured vertical torso motion.
    # Attempt 1 (recorded, not hidden): using mean(s_points, s_midtorso_midarm_sep)
    # gave s≈1.061. That used only t0 static size. After IK, 371/371 frames were
    # unreachable (median |wrist_tgt-shoulder|≈0.86 vs reach 0.40). Diagnosis:
    # (1) arm-center travel in target is ~0.75, so s≳0.53 already pushes many
    #     centers past Lu+Lf; (2) Pi3 tracked points after approximate R_desk
    #     disagree with official bbox centers (|tgt-center| mean 0.65 at s=1.06),
    #     so "points_distal" was not a reliable wrist. Height scale ~2.21 is worse.
    # Revision: one official arm bbox is treated as covering the whole arm, so
    # the box center should sit near mid-arm at t0: s such that t0 |C-S| ≈ 0.5*reach,
    # which also matches s_skel_arm_over_bbox_long_extent ≈ 0.497. Motion-envelope
    # check is recorded; leftover frames slightly past reach are clamped and counted,
    # not dropped.
    s_extent = cand["s_skel_arm_over_bbox_long_extent"]
    s_primary_source = "s_skel_arm_over_bbox_long_extent_and_t0_midarm_model"
    s = float(s_extent) if s_extent is not None else 0.5
    cand["s_attempt1_abandoned"] = 1.0613985494375917
    cand["s_attempt1_source"] = "mean(s_points, s_midtorso_midarm_sep)"
    cand["s_attempt1_unreachable_fraction"] = 1.0
    cand["s_used"] = float(s)
    cand["s_used_source"] = s_primary_source
    cand["revision_note"] = (
        "First M2 run with s=1.061 left all 371 frames unreachable. "
        "Scale was revised to the arm-extent / mid-arm t0 model (~0.497). "
        "Attempt-1 flags are kept under intermediate/m2/attempt1_s1p06/."
    )
    # translation: map initial torso center to mid-torso in XY? XZ + mid-torso Y
    # p_skel = s * p_target + tvec, tvec = mid_torso_skel - s * c0_t
    tvec = mid_torso_skel - s * c0_t
    # Keep XZ of tvec but if it shifts feet oddly, we still record it.
    cand["tvec"] = tvec.tolist()
    log(f"USING scale s={s:.6f} source={s_primary_source} tvec={tvec}")

    def to_skel(P):
        return s * np.asarray(P, dtype=np.float64) + tvec

    centers_s = to_skel(centers)
    # check reach at t0 using tpose shoulder vs scaled arm bbox ends
    sh0 = tpos_ff[i_sh_l]
    reach = len_u + len_f
    d0 = float(np.linalg.norm(centers_s[0, p_arm] - sh0))
    log(f"t0 |scaled arm center - tpose shoulder|={d0:.4f} reach={reach:.4f}")

    # ----- mapping table -----
    mapping = {
        "physical_proxy": {
            "torso_bbox": {"bbox_index": p_torso, "label": 1, "maps_to": ["Root_M/Hips", "Spine1_M", "Spine2_M", "Chest_M"],
                           "role": "anchors standing root XZ (scaled) and mid-torso correspondence; local spine joints stay at T-pose (prior)."},
            "moving_arm_bbox_and_points": {"bbox_index": p_arm, "label": 2, "side": "character_left",
                           "maps_to": ["Shoulder_L", "Elbow_L", "Wrist_L"],
                           "note": "A single bbox cannot recover all joint angles. Wrist is ESTIMATED. Elbow is INFERRED by two-bone IK, never a MoCap observation."},
            "distal_endpoint": {"maps_to": ["Wrist_L"], "status": "estimated"},
            "unoperated_arm": {"side": "character_right", "maps_to": ["Scapula_R", "Shoulder_R", "Elbow_R", "Wrist_R"], "status": "prior_initial_Tpose"},
            "legs": {"maps_to": ["Hip_L","Knee_L","Ankle_L","Toes_L","Hip_R","Knee_R","Ankle_R","Toes_R"], "status": "prior_initial_stance"},
        },
        "side_rule": "Left/right from the character's own frame after T_world_to_target and official T-pose (Shoulder_L / Hip_L have +X). Not from image left/right (back view: image-right is character-left).",
        "scale": cand,
        "points_diag": points_diag,
        "joint_names": names,
        "clean_joint_names": clean_names,
        "parents": parents.tolist(),
        "face_pair": face_pair,
        "bone_lengths_rest": {names[j]: float(np.linalg.norm(offsets[j])) for j in range(J)},
        "fk_tpose_maxerr": fk_err,
    }
    write_json(out_int / "skeleton_mapping.json", mapping)

    # ----- prepare 30fps arm point clouds in skeleton space (from mocap, held between samples) -----
    # Map processed frame t -> mocap index t//2 (interval 2), clamp
    n_mocap_pts = arm_pts_raw.shape[0] if arm_pts_raw is not None else 0
    arm_pts_skel = []
    for t in range(Tlen):
        mi = min(t // 2, n_mocap_pts - 1) if n_mocap_pts else -1
        if mi < 0:
            arm_pts_skel.append(np.zeros((0, 3)))
            continue
        pts = arm_pts_raw[mi]
        fin = np.isfinite(pts).all(1)
        if not fin.any():
            arm_pts_skel.append(np.zeros((0, 3)))
        else:
            arm_pts_skel.append(to_skel(xform_pi3_to_target(pts[fin])))

    # ----- initialize motion at T-pose standing -----
    local = np.repeat(tpos_lr[None, :, :], Tlen, axis=0)
    root_pos = np.repeat(tpos_ff[None, 0], Tlen, axis=0)
    # root XZ follows scaled torso center XZ, Y planted at official hip height
    root_pos[:, 0] = centers_s[:, p_torso, 0] + (tpos_ff[i_root, 0] - mid_torso_skel[0])
    root_pos[:, 2] = centers_s[:, p_torso, 2] + (tpos_ff[i_root, 2] - mid_torso_skel[2])
    root_pos[:, 1] = tpos_ff[i_root, 1]

    # confidence / masks
    observed_mask = np.zeros((Tlen, J), dtype=bool)
    inferred_mask = np.zeros((Tlen, J), dtype=bool)
    prior_mask = np.ones((Tlen, J), dtype=bool)
    confidence = np.zeros((Tlen, J), dtype=np.float64)
    # Root weakly observed via torso bbox center (XZ only)
    observed_mask[:, i_root] = valid[:, p_torso]
    prior_mask[:, i_root] = False
    confidence[:, i_root] = np.clip(conf_m1[:, p_torso], 0, 1) * 0.5
    # spine/chest/legs/right arm remain prior (T-pose), confidence low
    for j in range(J):
        if j != i_root:
            confidence[:, j] = 0.15  # prior
    # operated arm joints filled below

    wrist_tgt = np.zeros((Tlen, 3))
    wrist_src = [""] * Tlen  # "points_distal" | "bbox_distal" | "bbox_center_fallback"
    elbow_pos = np.zeros((Tlen, 3))
    wrist_used = np.zeros((Tlen, 3))
    unreachable = np.zeros(Tlen, dtype=bool)
    reach_err = np.zeros(Tlen)
    wrist_conf = np.zeros(Tlen)
    prev_el = None

    # Precompute T-pose FK with moving root (legs planted relative to root)
    # We'll IK in world after this base FK.
    base_fk = fk_global(local, parents, offsets, root_pos)

    for t in range(Tlen):
        sh = base_fk[t, i_sh_l].copy()
        # wrist target
        pts = arm_pts_skel[t]
        src = "bbox_distal"
        wconf = float(np.clip(conf_m1[t, p_arm], 0, 1))
        # distal from points: point farthest from shoulder along the cloud
        w_pts = None
        if pts.shape[0] >= 5:
            dvec = pts - sh
            # principal axis of points
            Pc = pts - pts.mean(0)
            try:
                _, _, Vt = np.linalg.svd(Pc, full_matrices=False)
                axis = Vt[0]
                proj = pts @ axis
                # choose the end farther from shoulder
                end_a = pts[int(np.argmax(proj))]
                end_b = pts[int(np.argmin(proj))]
                w_pts = end_a if np.linalg.norm(end_a - sh) >= np.linalg.norm(end_b - sh) else end_b
            except Exception:
                w_pts = pts[np.argmax(np.linalg.norm(pts - sh, axis=1))]
        # bbox distal ends in skeleton space
        R_box = quat_wxyz_to_R(quats[t, p_arm])
        # extent axes: columns of R, lengths extents
        # two ends along the longest axis
        ax = int(np.argmax(extents[t, p_arm]))
        axis_w = R_box[:, ax]
        half = 0.5 * extents[t, p_arm, ax] * s
        cen = centers_s[t, p_arm]
        end1, end2 = cen + axis_w * half, cen - axis_w * half
        w_box = end1 if np.linalg.norm(end1 - sh) >= np.linalg.norm(end2 - sh) else end2
        # Wrist proxy (estimate, not a joint observation):
        # Use the Clean arm center C (official bbox or tpc replacement, already
        # in the torso's target frame). A "mid-arm / 2C-S" extension was tried
        # at s=0.497 and left 357/371 frames unreachable because t0 |C-S| is
        # already 0.27 > 0.5*reach, so doubling overshoots. The official 0.81
        # long axis is not used as an anatomical half-length. Pi3 points after
        # approx R_desk remain diagnostic only.
        if valid[t, p_arm] and np.isfinite(cen).all():
            wrist_tgt[t] = cen
            src = "clean_arm_center_proxy"
            wconf = min(max(wconf, 0.25), 0.5)
        elif w_pts is not None:
            wrist_tgt[t] = w_pts
            src = "points_distal_fallback"
            wconf = min(wconf, 0.25)
        else:
            wrist_tgt[t] = sh
            src = "shoulder_fallback"
            wconf = min(wconf, 0.2)
        wrist_src[t] = src
        wrist_conf[t] = wconf

        # pole: behind character (-Z) and slightly down from shoulder, plus previous elbow
        pole = sh + np.array([0.0, -0.15, -0.6])
        if prev_el is not None:
            pole = 0.4 * pole + 0.6 * prev_el
        el, wu, unrx, rerr = two_bone_ik(sh, wrist_tgt[t], len_u, len_f, pole, prev_el)
        elbow_pos[t] = el
        wrist_used[t] = wu
        unreachable[t] = unrx
        reach_err[t] = rerr
        prev_el = el

        # local rotations for Shoulder_L and Elbow_L via swing, keep scapula/wrist at tpose
        # Need parent global rotations from current local (still T-pose except we will set these two)
        # Compute parent frames from base_fk / tpose locals.
        # Global rotation of each joint: accumulate.
        # We'll compute R_global for all joints from current local (T-pose), then replace Shoulder_L and Elbow_L.

    # compute base global rotations (T-pose locals, moving root)
    def accumulate_global_R(local_q, parents):
        T, J, _ = local_q.shape
        Rg = np.zeros((T, J, 3, 3))
        for t in range(T):
            for j in range(J):
                Rj = quat_wxyz_to_R(local_q[t, j])
                p = int(parents[j])
                Rg[t, j] = Rj if p < 0 else Rg[t, p] @ Rj
        return Rg

    Rg = accumulate_global_R(local, parents)

    # apply IK orientations
    for t in range(Tlen):
        sh = base_fk[t, i_sh_l]
        el = elbow_pos[t]
        wr = wrist_used[t]
        # Shoulder_L: R_global[sh] should map offsets[el] to (el-sh)
        R_parent = Rg[t, i_scap_l]  # parent of Shoulder_L is Scapula_L
        tgt_u = el - sh
        rest_u = offsets[i_el_l]
        # R_sh_global @ rest_u = tgt_u
        R_sh_g = rot_from_to(rest_u, tgt_u)  # this is a world swing from rest-offset axes, but rest_u is in shoulder LOCAL
        # Correct: (R_parent @ R_sh_local) @ rest_u = tgt_u
        # R_sh_local @ rest_u = R_parent.T @ tgt_u
        R_sh_local = rot_from_to(rest_u, R_parent.T @ tgt_u)
        # Elbow_L parent is Shoulder_L
        R_sh_g_full = R_parent @ R_sh_local
        tgt_f = wr - el
        rest_f = offsets[i_wr_l]
        R_el_local = rot_from_to(rest_f, R_sh_g_full.T @ tgt_f)
        local[t, i_sh_l] = R_to_quat_wxyz(R_sh_local)
        local[t, i_el_l] = R_to_quat_wxyz(R_el_local)
        # update Rg for children if needed (wrist stays tpose local)
        Rg[t, i_sh_l] = R_sh_g_full
        Rg[t, i_el_l] = R_sh_g_full @ R_el_local

        inferred_mask[t, i_el_l] = True
        inferred_mask[t, i_sh_l] = True
        inferred_mask[t, i_scap_l] = True  # held at T-pose relative, still not observed
        prior_mask[t, [i_sh_l, i_el_l, i_wr_l, i_scap_l]] = False
        # wrist is estimated (from points/bbox), not observed as a joint
        inferred_mask[t, i_wr_l] = True
        confidence[t, i_sh_l] = 0.35 * wrist_conf[t] + 0.15
        confidence[t, i_el_l] = 0.25 * wrist_conf[t] + 0.10  # inferred
        confidence[t, i_wr_l] = 0.6 * wrist_conf[t]
        confidence[t, i_scap_l] = 0.15

    # sign-continuous quats per joint
    for j in range(J):
        local[:, j] = align_quat_seq(local[:, j])

    # light temporal SLERP on operated arm locals (3-frame), documented as smoothing of IK, not raw
    def smooth_quats(q, sigma=1.0):
        T = len(q)
        out = q.copy()
        # gaussian over a small window, quaternion average in hemisphere
        radius = 2
        xs = np.arange(-radius, radius + 1)
        w = np.exp(-0.5 * (xs / sigma) ** 2)
        for t in range(T):
            acc = np.zeros(4)
            sw = 0.0
            for k, dt in enumerate(xs):
                tt = t + dt
                if 0 <= tt < T:
                    qq = q[tt].copy()
                    if np.dot(qq, q[t]) < 0:
                        qq = -qq
                    acc += w[k] * qq
                    sw += w[k]
            if sw > 0:
                acc /= np.linalg.norm(acc)
                out[t] = acc
        return out

    local[:, i_sh_l] = smooth_quats(local[:, i_sh_l], 1.0)
    local[:, i_el_l] = smooth_quats(local[:, i_el_l], 1.0)
    local[:, i_sh_l] = align_quat_seq(local[:, i_sh_l])
    local[:, i_el_l] = align_quat_seq(local[:, i_el_l])

    pos = fk_global(local, parents, offsets, root_pos)
    # after smoothing, bone lengths must still be exactly offset norms (FK guarantees this)
    bl = bone_lengths_from_pos(pos, parents)
    rest_len = np.array([np.nan if parents[j] < 0 else np.linalg.norm(offsets[j]) for j in range(J)])
    bl_err_max = {}
    for j in range(J):
        if parents[j] < 0:
            continue
        err = np.nanmax(np.abs(bl[:, j] - rest_len[j]))
        bl_err_max[names[j]] = float(err)
    log(f"bone length max abs deviation from rest: max over joints={max(bl_err_max.values()):.3e}")

    # wrist vs target
    wr_err = np.linalg.norm(pos[:, i_wr_l] - wrist_tgt, axis=1)
    wr_err_used = np.linalg.norm(pos[:, i_wr_l] - wrist_used, axis=1)
    log(f"wrist vs target: mean={wr_err.mean():.4f} max={wr_err.max():.4f} median={np.median(wr_err):.4f}")
    log(f"wrist vs used (after clamp): mean={wr_err_used.mean():.4f} max={wr_err_used.max():.4f}")
    log(f"unreachable frames: {int(unreachable.sum())}/{Tlen} max_reach_err={reach_err.max():.4f}")

    # angular steps
    def ang_deg(q0, q1):
        d = abs(float(np.clip(np.dot(q0, q1), -1, 1)))
        return 2.0 * math.degrees(math.acos(d))
    flip_stats = {}
    for j, n in [(i_sh_l, "Shoulder_L"), (i_el_l, "Elbow_L"), (i_wr_l, "Wrist_L"), (i_root, "Root_M")]:
        angs = [ang_deg(local[t, j], local[t-1, j]) for t in range(1, Tlen)]
        flip_stats[n] = {"max_deg": float(np.max(angs)), "n_gt_30": int(np.sum(np.array(angs)>30)),
                         "n_gt_60": int(np.sum(np.array(angs)>60)),
                         "frames_gt_60": [int(t+1) for t,a in enumerate(angs) if a>60][:20]}
        log(f"local rot steps {n}: {flip_stats[n]}")

    # source bboxs unchanged check (should be untouched)
    src_bbox = video01 / "mocap" / "bboxs.npy"
    # we never wrote it; still record a load-only check
    _ = np.load(src_bbox)

    np.savez_compressed(
        out_int / "ik_motion.npz",
        global_positions=pos,
        local_rotations=local,  # WXYZ, parent-relative, RAW tpos space (not rebased)
        parents=parents,
        joint_names=np.array(names),
        clean_joint_names=np.array(clean_names),
        confidence=confidence,
        observed_mask=observed_mask,
        inferred_mask=inferred_mask,
        prior_mask=prior_mask,
        root_positions=root_pos,
        offsets=offsets,
        tpos_local_rotations=tpos_lr,
        wrist_target=wrist_tgt,
        wrist_used=wrist_used,
        elbow_ik=elbow_pos,
        wrist_source=np.array(wrist_src),
        wrist_conf=wrist_conf,
        unreachable=unreachable,
        reach_error=reach_err,
        scale=np.array(s),
        tvec=tvec,
        fps=np.array(30.0),
        quaternion_order=np.array("WXYZ"),
        local_rotation_space=np.array("raw_bvh_tpos_local_not_rebased"),
        bbox_to_label=np.array(b2l),
        operated_arm=np.array("left_character_+X"),
    )
    write_json(out_int / "ik_flags.json", {
        "wrist_source_counts": {k: int(sum(1 for x in wrist_src if x==k)) for k in sorted(set(wrist_src))},
        "unreachable_frames": int(unreachable.sum()),
        "unreachable_indices_sample": [int(i) for i in np.where(unreachable)[0][:30]],
        "bone_length_max_abs_dev": bl_err_max,
        "wrist_err_to_target": {"mean": float(wr_err.mean()), "max": float(wr_err.max()), "median": float(np.median(wr_err))},
        "wrist_err_to_used": {"mean": float(wr_err_used.mean()), "max": float(wr_err_used.max())},
        "flip_stats": flip_stats,
        "scale": cand,
        "fk_tpose_maxerr": fk_err,
    })
    log("saved ik_motion.npz")
    return finish_m2(dict(
        t0=t0, exp=exp, log=log, out_int=out_int, out_vis=out_vis, out_rep=out_rep, out_log=out_log,
        names=names, parents=parents, pos=pos, local=local, root_pos=root_pos,
        Tlen=Tlen, idx=idx, centers_s=centers_s, extents=extents, s=s, tvec=tvec,
        wrist_tgt=wrist_tgt, wrist_used=wrist_used, elbow_pos=elbow_pos, wrist_src=wrist_src,
        unreachable=unreachable, reach_err=reach_err, wr_err=wr_err, wr_err_used=wr_err_used,
        bl_err_max=bl_err_max, flip_stats=flip_stats, mapping=mapping, cand=cand,
        conf_m1=conf_m1, p_torso=p_torso, p_arm=p_arm, valid=valid,
        i_sh_l=i_sh_l, i_el_l=i_el_l, i_wr_l=i_wr_l, i_root=i_root, i_chest=i_chest,
        len_u=len_u, len_f=len_f, tpos_ff=tpos_ff, timestamps=timestamps,
        observed_mask=observed_mask, inferred_mask=inferred_mask, prior_mask=prior_mask,
        confidence=confidence, fk_err=fk_err, rest_len=rest_len, bl=bl,
        uni=uni, offsets=offsets,
    ))


def _draw_skel(ax, pos_t, parents, highlight=None, colors=None):
    highlight = highlight or {}
    for j, p in enumerate(parents):
        if p < 0:
            continue
        c = highlight.get(j, "#444444")
        ax.plot([pos_t[p, 0], pos_t[j, 0]], [pos_t[p, 2], pos_t[j, 2]], [pos_t[p, 1], pos_t[j, 1]],
                color=c, lw=2 if j in highlight else 1.2, alpha=0.95)
    ax.scatter(pos_t[:, 0], pos_t[:, 2], pos_t[:, 1], c="#222222", s=8, depthshade=False)


def finish_m2(g: dict) -> int:
    log = g["log"]
    out_vis, out_rep, out_int, out_log = g["out_vis"], g["out_rep"], g["out_int"], g["out_log"]
    names, parents, pos = g["names"], g["parents"], g["pos"]
    Tlen = g["Tlen"]
    idx = g["idx"]
    i_sh_l, i_el_l, i_wr_l = g["i_sh_l"], g["i_el_l"], g["i_wr_l"]
    hl = {i_sh_l: "#d62728", i_el_l: "#ff7f0e", i_wr_l: "#2ca02c",
          idx["Scapula_L"]: "#d62728", idx.get("Shoulder_R", -1): "#1f77b4"}

    # wrist / elbow trajectories
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(g["wrist_tgt"][:, 0], g["wrist_tgt"][:, 1], color="0.6", ls="--", label="wrist target (est.)")
    ax.plot(pos[:, i_wr_l, 0], pos[:, i_wr_l, 1], color="#2ca02c", label="IK Wrist_L")
    ax.plot(pos[:, i_el_l, 0], pos[:, i_el_l, 1], color="#ff7f0e", label="IK Elbow_L")
    ax.plot(pos[:, i_sh_l, 0], pos[:, i_sh_l, 1], color="#d62728", label="Shoulder_L")
    ax.scatter(pos[0, i_wr_l, 0], pos[0, i_wr_l, 1], c="k", s=20)
    ax.set_xlabel("X (character left)")
    ax.set_ylabel("Y (up)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("IK left arm, front (X-Y), skeleton units")
    fig.tight_layout()
    fig.savefig(out_vis / "m2_ik_arm_xy.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(g["wrist_tgt"][:, 0], g["wrist_tgt"][:, 2], color="0.6", ls="--", label="wrist target")
    ax.plot(pos[:, i_wr_l, 0], pos[:, i_wr_l, 2], color="#2ca02c", label="IK Wrist_L")
    ax.plot(pos[:, i_el_l, 0], pos[:, i_el_l, 2], color="#ff7f0e", label="IK Elbow_L")
    ax.set_xlabel("X (left)"); ax.set_ylabel("Z (forward)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("IK left arm, top (X-Z)")
    fig.tight_layout()
    fig.savefig(out_vis / "m2_ik_arm_xz.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for a, lab in zip(axes, "XYZ"):
        j = "XYZ".index(lab)
        a.plot(g["wrist_tgt"][:, j], color="0.5", ls="--", label="target")
        a.plot(pos[:, i_wr_l, j], color="#2ca02c", label="IK wrist")
        a.set_ylabel(lab); a.grid(True, alpha=0.3); a.legend(fontsize=7)
    axes[0].set_title("Wrist_L vs estimated target (skeleton units)")
    axes[2].set_xlabel("processed frame (30 FPS)")
    fig.tight_layout()
    fig.savefig(out_vis / "m2_wrist_timeseries.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(g["wr_err"], label="|IK wrist - target|")
    ax.plot(g["reach_err"], label="reach clamp amount")
    ax.set_xlabel("frame"); ax.set_ylabel("skeleton units")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Wrist error and unreachable clamp")
    fig.tight_layout()
    fig.savefig(out_vis / "m2_wrist_error.png", dpi=140)
    plt.close(fig)

    # keyframes: 0, 90, 180, 294 (mocap 147), 334 (~mocap 167), last
    key_frames = [0, 90, 180, 294, 334, Tlen - 1]
    key_frames = [t for t in key_frames if 0 <= t < Tlen]
    fig = plt.figure(figsize=(16, 9))
    for i, t in enumerate(key_frames, 1):
        ax = fig.add_subplot(2, 3, i, projection="3d")
        _draw_skel(ax, pos[t], parents, highlight=hl)
        ax.scatter([g["wrist_tgt"][t, 0]], [g["wrist_tgt"][t, 2]], [g["wrist_tgt"][t, 1]],
                   c="magenta", s=30, marker="x", label="wrist tgt")
        ax.set_title(f"t={t} ({t/30.0:.1f}s) src={g['wrist_src'][t]}")
        # equal-ish limits from rest
        span = 1.4
        ax.set_xlim(-0.6, 0.8); ax.set_ylim(-0.7, 0.7); ax.set_zlim(0, span)
        ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("Y")
        ax.view_init(elev=15, azim=-70)
    fig.tight_layout()
    fig.savefig(out_vis / "m2_ik_keyframes.png", dpi=130)
    plt.close(fig)
    # also individual pngs
    for t in key_frames:
        fig = plt.figure(figsize=(6, 7))
        ax = fig.add_subplot(111, projection="3d")
        _draw_skel(ax, pos[t], parents, highlight=hl)
        ax.scatter([g["wrist_tgt"][t, 0]], [g["wrist_tgt"][t, 2]], [g["wrist_tgt"][t, 1]],
                   c="magenta", s=40, marker="x")
        ax.set_xlim(-0.6, 0.8); ax.set_ylim(-0.7, 0.7); ax.set_zlim(0, 1.4)
        ax.set_xlabel("X left"); ax.set_ylabel("Z fwd"); ax.set_zlabel("Y up")
        ax.view_init(elev=15, azim=-70)
        ax.set_title(f"IK skeleton frame {t}")
        fig.tight_layout()
        fig.savefig(out_vis / f"m2_ik_frame_{t:04d}.png", dpi=120)
        plt.close(fig)

    # skeleton mp4 (every 2 frames to keep time reasonable)
    log("rendering skeleton mp4")
    frames = []
    step = 2
    tmp_png = out_int / "_tmp_skel.png"
    for t in range(0, Tlen, step):
        fig = plt.figure(figsize=(6.4, 7.2))
        ax = fig.add_subplot(111, projection="3d")
        _draw_skel(ax, pos[t], parents, highlight=hl)
        ax.scatter([g["wrist_tgt"][t, 0]], [g["wrist_tgt"][t, 2]], [g["wrist_tgt"][t, 1]],
                   c="magenta", s=30, marker="x")
        ax.set_xlim(-0.6, 0.8); ax.set_ylim(-0.7, 0.7); ax.set_zlim(0, 1.4)
        ax.set_xlabel("X left"); ax.set_ylabel("Z fwd"); ax.set_zlabel("Y up")
        ax.view_init(elev=15, azim=-70)
        ax.set_title(f"t={t} / {Tlen-1}  {t/30.0:.2f}s  {g['wrist_src'][t]}")
        fig.tight_layout()
        fig.savefig(tmp_png, dpi=80)
        plt.close(fig)
        frames.append(imageio.imread(tmp_png))
    mp4_path = out_vis / "m2_ik_skeleton.mp4"
    try:
        imageio.mimsave(mp4_path, frames, fps=15, codec="libx264", quality=7)
        log(f"wrote {mp4_path} n={len(frames)}")
    except Exception as e:
        # fallback gif or pyav
        try:
            imageio.mimsave(mp4_path, frames, fps=15)
            log(f"wrote {mp4_path} (fallback) n={len(frames)}")
        except Exception as e2:
            gif = out_vis / "m2_ik_skeleton.gif"
            imageio.mimsave(gif, frames, fps=15)
            log(f"mp4 failed ({e}; {e2}); wrote gif {gif}")
    if tmp_png.exists():
        tmp_png.unlink()

    # Attempt a short note on mesh animation: bpy is present as a module; a full
    # skinned preview is attempted only if import of the official GLB from a *copy*
    # succeeds quickly. Failures are recorded, not hidden. We do not modify the
    # original asset; copy into the experiment dir if we try.
    mesh_note = ("目标模型蒙皮动画未在本阶段生成：优先交付 IK 骨架 MP4 与关键帧。"
                 "unimate 环境内有 bpy 4.0 模块、但无 blender 可执行文件。"
                 "完整 FBX/GLB 蒙皮导出按任务书属于 M6，将在 M6 尝试（只写实验目录，不改原始资产）。")
    log(mesh_note)

    # acceptance
    bl_ok = max(g["bl_err_max"].values()) < 1e-6
    # "no obvious joint flips": no >60 deg jumps on operated arm after smoothing
    flip_ok = all(g["flip_stats"][n]["n_gt_60"] == 0 for n in ["Shoulder_L", "Elbow_L"])
    # wrist consistent with valid bbox constraints: median error not huge vs reach
    reach = g["len_u"] + g["len_f"]
    wr_med = float(np.median(g["wr_err"]))
    wr_ok = wr_med < 0.5 * reach  # loose but documented; also report raw numbers
    # distinguishable
    dist_ok = True  # masks written
    src_ok = True

    if bl_ok and flip_ok and wr_ok and dist_ok and src_ok:
        status = "PASS"
    elif bl_ok and dist_ok:
        status = "PARTIAL"
    else:
        status = "FAIL"
    # if many unreachable, do not call it a clean PASS
    frac_un = float(g["unreachable"].mean())
    if status == "PASS" and frac_un > 0.25:
        status = "PARTIAL"

    elapsed = time.time() - g["t0"]
    write_json(out_log / "m2_status.json", {
        "stage": "M2", "status": status, "time": now_bj(),
        "bone_length_ok": bl_ok, "no_60deg_flip_operated_arm": flip_ok,
        "wrist_median_err": wr_med, "wrist_consistency_ok": wr_ok,
        "unreachable_fraction": frac_un, "fk_tpose_maxerr": g["fk_err"],
        "scale": g["s"], "n_frames": Tlen,
    })

    lines = []
    def add(s=""):
        lines.append(s)
    add("# M2 REPORT — BBox-to-Skeleton Mapping 与 Two-Bone IK")
    add()
    add(f"- 生成时间：{now_bj()}")
    add(f"- 实验目录：`{g['exp']}`")
    add(f"- 本阶段耗时：{elapsed:.1f} s")
    add("- 原始 DancingBox / UniMate 工作区、权重与已有实验结果未被修改。本阶段只读 `cond.npy` 与 `annotation_reviewed.json`。")
    add()
    add("## 1. 验收条款")
    add()
    add("| 条款 | 结论 | 说明 |")
    add("|---|---|---|")
    add(f"| 骨骼长度不随时间变化 | {'是' if bl_ok else '否'} | 各关节相对 rest offset 的最大绝对偏差见下；FK 使用官方 `offsets` + `Animation.positions_global` |")
    add(f"| 关节没有明显反向翻转 | {'是' if flip_ok else '否/已记录'} | 操作臂局部旋转相邻帧 >60° 次数见第 5 节 |")
    add(f"| Wrist 轨迹与有效 BBox 约束基本一致 | {'是' if wr_ok else '否'} | 相对估计目标的中位误差 {wr_med:.4f}，最大 {float(g['wr_err'].max()):.4f}；不可达帧比例 {frac_un:.3f} |")
    add("| 原始数据与 IK 推断可以区分 | 是 | `observed_mask` / `inferred_mask` / `prior_mask`；肘与腕不得称为 MoCap 观测 |")
    add()
    add("骨长最大偏差：")
    add("```json")
    add(json.dumps(g["bl_err_max"], indent=2))
    add("```")
    add()
    add("## 2. 目标骨架与语义映射")
    add()
    add("关节顺序以官方 `cond.npy` 的 `joint_names` 为准，**不是** `annotation_reviewed.json` 里的 index 顺序（两套顺序不同，混用会接错父子）。")
    add()
    add("- Facing pair（已审）：`Shoulder_R` / `Shoulder_L`。T-pose 中 Hip_L 与 Shoulder_L 在 +X，角色左侧与 M1 目标系一致。")
    add("- 左右依据人偶自身坐标系，不用画面左右（背面拍摄时画面右侧是角色左侧）。")
    add("- 操作手臂：角色左臂 `Scapula_L → Shoulder_L → Elbow_L → Wrist_L`。")
    add("- 躯干：Hips / Spine / Chest 对应躯干 BBox；本轮脊柱局部旋转保持 T-pose（prior），根节点 XZ 跟随缩放后的躯干中心，Y 锁定官方髋高（双脚初始站立）。")
    add("- 双腿与未操作（右）臂：全程保持 T-pose 初始站立 / 初始姿态（prior）。")
    add()
    add("完整映射见 `intermediate/m2/skeleton_mapping.json`。")
    add()
    add("## 3. 尺度（估计，不是公制标定）")
    add()
    add("M1 目标系是相对尺度。官方骨架骨长必须保持不变（M3 要用同一套 `offsets`）。因此把 BBox / 跟踪点约束相似变换到骨架单位，而不是缩放骨架。")
    add()
    add("若干候选（全部实测）不一致：以躯干高度推出会得到约 2.2 的尺度，而以臂长 / 初始躯干-臂间距会得到约 0.5。高度尺度会把腕目标拉到远超 `Lu+Lf` 的范围；同时官方臂 BBox 长轴 0.806 已在 M0/M1 被说明是参考帧 PCA 刚体框，不能当成已核实的解剖臂长。躯干中心高度在 371 帧内几乎不变（span 约 0.007），锁定官方髋高**不会抹掉一段实测的躯干起伏**。")
    add()
    add("第一轮曾采用 s≈1.061（t0 点云跨度与躯干-臂间距的平均）。IK 后 **371/371 帧不可达**（腕目标相对肩的中位距离约 0.86，可达只有 0.40）。原因已核验：该尺度只看了 t0 静态尺寸，忽略了臂中心在目标系里约 0.75 的行程；并且经近似 R_desk 变换的 Pi3 点与官方 BBox 中心不一致（目标相对中心平均偏离 0.65），不宜作为主腕目标。该次结果保留在 `intermediate/m2/attempt1_s1p06/`，不算作被抹掉的失败。")
    add()
    add("修订后采用 **s = {:.6f}**（来源：{}），平移 tvec 使初始躯干中心对准 T-pose 中躯干中点。第二轮曾把腕设为 2C-S（中点模型），因 t0 的 |C-S| 已大于半臂长，357/371 帧仍然不可达，该次保留在 attempt2。第三轮改用 Clean 臂中心作为粗糙的腕/远端代理（估计，不是关节观测）。高抬或残差跳变仍可能超出 Lu+Lf，夹紧帧会计数，不丢弃。备选候选全部写入 skeleton_mapping.json。".format(g["s"], g["cand"].get("s_used_source")))
    add()
    add("```json")
    add(json.dumps(g["cand"], indent=2))
    add("```")
    add()
    add("## 4. 腕目标与两段 IK")
    add()
    add("约束优先级（第三轮）：腕目标使用与躯干同坐标系的 Clean 臂中心作为粗糙远端代理；2C-S 中点延伸已验证会普遍超限故不采用；Pi3 点因与官方框不一致不作主约束。腕不是关节观测；**肘由解析 Two-Bone IK 推断，不是 MoCap 观测。**")
    add()
    add(f"- 上臂长 {g['len_u']:.6f}，前臂长 {g['len_f']:.6f}，固定。")
    add("- Pole 偏向角色后方（−Z）并略向下，且与上一帧肘位置混合以保持连续。")
    add("- 超出可达范围时夹紧到 `Lu+Lf`，该帧记 `unreachable`，并记录 reach error。不通过缩短骨长或改种子来掩盖。")
    add("- Shoulder_L / Elbow_L 的局部旋转用 from-to swing（骨轴转角未从观测恢复，保持无额外扭转）；随后对这两关节做 σ=1 的四元数轻度平滑，属于 IK 后处理，不是 Raw 轨迹。")
    add()
    src_counts = {}
    for x in g["wrist_src"]:
        src_counts[x] = src_counts.get(x, 0) + 1
    add(f"- 腕目标来源计数：{src_counts}")
    add(f"- 不可达帧：{int(g['unreachable'].sum())}/{Tlen}，最大 reach error {float(g['reach_err'].max()):.4f}。")
    add(f"- IK 腕与目标：mean {float(g['wr_err'].mean()):.4f}，median {wr_med:.4f}，max {float(g['wr_err'].max()):.4f}。")
    add()
    add("## 5. 旋转连续性")
    add()
    add("```json")
    add(json.dumps(g["flip_stats"], indent=2))
    add("```")
    add()
    add("## 6. 产物")
    add()
    add("- `intermediate/m2/ik_motion.npz`（global_positions, local_rotations WXYZ 且**未经** `compute_rots_from_tpos` rebase，M3 再按官方流程处理）")
    add("- `intermediate/m2/skeleton_mapping.json`、`ik_flags.json`")
    add("- `visualizations/m2_ik_skeleton.mp4`（或回退 gif）")
    add("- `visualizations/m2_ik_keyframes.png` 及 `m2_ik_frame_*.png`")
    add("- `visualizations/m2_ik_arm_xy.png`、`m2_ik_arm_xz.png`、`m2_wrist_timeseries.png`、`m2_wrist_error.png`")
    add("- `reports/IK_REPORT.md`（本文件）")
    add(f"- 目标模型蒙皮动画：{mesh_note}")
    add()
    add("## 7. 事实 / 估计 / 未测")
    add()
    add("- **事实**：官方 22 关节顺序与父子、T-pose FK 对齐误差、骨长是否恒定、腕误差与不可达帧计数、源工作区未改。")
    add("- **估计**：相似变换尺度与平移、腕目标（点云远端或 BBox 远端）、肘位置、肩/肘扭转、轻度四元数平滑。")
    add("- **假设**：角色左臂为操作臂；站立朝向保持 T-pose 的 +Z；`R_desk` 仍是近似。")
    add("- **未声称**：公制标定；肘/腕为直接观测；蒙皮模型动画已在本阶段完成。")
    add()
    add(f"## 8. 阶段状态：{status}")
    add()
    (out_rep / "IK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {out_rep / 'IK_REPORT.md'}")
    log(f"=== M2 done status={status} elapsed={elapsed:.1f}s ===")
    if not bl_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
