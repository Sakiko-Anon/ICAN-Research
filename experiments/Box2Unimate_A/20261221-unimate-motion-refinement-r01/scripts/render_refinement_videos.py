#!/usr/bin/env python3
"""Render synchronized side-by-side comparison videos & contact sheets for
20261221-unimate-motion-refinement-r01 (run in s1bbox env with cv2).

Shows: Ref | R0 SLERP | R1 PCHIP | R2 PureNoise | R4 PCHIP+Reflow | R5 +KinCorr
Also builds a combined summary_refinement_reel.mp4.
"""
import ctypes as ct
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
PREV = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01")
PRIOR = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
RASTER_SO = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/scripts/raster.so")
VID_DIR = EXP / "comparisons/videos"
SHEET_DIR = EXP / "comparisons/contact_sheets"
VID_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP / "scripts"))
from common_refinement import interp_pose_sequence, make_gap_observed_indices, make_keyframe_indices

M = ct.CDLL(str(RASTER_SO)).raster
M.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int]


def load_lbs_cache():
    z = np.load(PRIOR / "intermediate/xbot_lbs_cache.npz")
    rest_v = z["rest_verts"].astype(np.float64)
    faces = np.ascontiguousarray(z["faces"], dtype=np.int32)
    colors = np.ascontiguousarray(z["colors"][:, ::-1], dtype=np.uint8)
    weights = z["weights"].astype(np.float64)
    rest_mats = z["rest_mats"].astype(np.float64)
    meta = json.loads((PRIOR / "intermediate/rig52_meta.json").read_text(encoding="utf-8"))
    orig = np.asarray(meta["tpos_first_frame"], dtype=np.float64)
    dest = rest_mats[:, :3, 3]
    u, s, vt = np.linalg.svd((orig - orig.mean(0)).T @ (dest - dest.mean(0)))
    basis = u @ vt
    if np.linalg.det(basis) < 0:
        u[:, -1] *= -1
        basis = u @ vt
    sc = float(s.sum() / ((orig - orig.mean(0)) ** 2).sum())
    off = dest.mean(0) - sc * orig.mean(0) @ basis
    top4 = np.argsort(-weights, axis=1)[:, :4]
    topw = np.take_along_axis(weights, top4, axis=1)
    topw /= np.maximum(topw.sum(axis=1, keepdims=True), 1e-8)
    inv_rest = np.linalg.inv(rest_mats)
    return rest_v, faces, colors, top4, topw, rest_mats, inv_rest, basis, sc, off


def render_xbot_frame(pos_t, lrot_t, parents, lbs, w, h, yaw_deg=22.0, center_xz=None):
    rest_v, faces, colors, top4, topw, rest_mats, inv_rest, basis, sc, off = lbs
    J = len(parents)
    grot = np.empty((J, 3, 3), dtype=np.float64)
    for j in range(J):
        r = Rotation.from_quat(lrot_t[j, [1, 2, 3, 0]]).as_matrix()
        p = int(parents[j])
        grot[j] = r if p < 0 else grot[p] @ r
    # Center horizontally around root XZ so walking/running stays cleanly framed!
    p_shift = pos_t.copy()
    if center_xz is not None:
        p_shift[:, 0] -= center_xz[0]
        p_shift[:, 2] -= center_xz[1]
    M_cur = np.zeros((J, 4, 4), dtype=np.float64)
    qs = basis.T
    for j in range(J):
        M_cur[j, :3, :3] = qs @ grot[j] @ qs.T @ rest_mats[j, :3, :3]
        M_cur[j, :3, 3] = sc * p_shift[j] @ basis + off
        M_cur[j, 3, 3] = 1.0
    skin = M_cur @ inv_rest
    V = len(rest_v)
    vh = np.concatenate([rest_v, np.ones((V, 1))], axis=1)
    out_v = np.zeros((V, 3), dtype=np.float64)
    for k in range(4):
        idx = top4[:, k]
        wk = topw[:, k:k + 1]
        out_v += wk * np.einsum("vij,vj->vi", skin[idx, :3, :], vh)
    v_yup = (out_v - off) @ basis.T / sc
    ang = np.deg2rad(yaw_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    vx = v_yup[:, 0] * ca + v_yup[:, 2] * sa
    vy = v_yup[:, 1]
    vz = -v_yup[:, 0] * sa + v_yup[:, 2] * ca
    scale = (h * 0.65) / 1.70
    u = vx * scale + w * 0.5
    v = (h - 28) - vy * scale
    verts_proj = np.ascontiguousarray(np.column_stack([u, v, vz * scale]), dtype=np.float32)
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.line(img, (0, h - 28), (w, h - 28), (205, 205, 205), 1)
    M(verts_proj.ctypes.data, faces.ctypes.data, colors.ctypes.data, len(faces), img.ctypes.data, w, h)
    return img


def load_ref(cid):
    if cid.startswith("S0"):
        z = np.load(PREV / "features/encoded" / f"{cid}.npz")
        return z["gt_global_positions"][:60], z["gt_local_rotations"][:60], z["parents"].astype(np.int32), z["tpos_offsets"].astype(np.float64), "Digital GT"
    z = np.load(EXP / "inputs/natural_motion" / f"{cid}.npz")
    return z["global_positions"][:60], z["local_rotations"][:60], z["parents"].astype(np.int32), z["tpos_offsets"].astype(np.float64), "D3 Nat Ref"


def render_strip(cid, split_sub, task_tag, obs, r2_dir, r4_dir, out_name, lbs, w=230, h=280):
    ref_p, ref_q, parents, offsets, ref_lbl = load_ref(cid)
    r0_p, r0_q = interp_pose_sequence(ref_q, ref_p[:, 0], obs, "slerp", offsets, parents)
    r1_p, r1_q = interp_pose_sequence(ref_q, ref_p[:, 0], obs, "pchip", offsets, parents)
    z2 = np.load(r2_dir / "raw_outputs.npz")
    z4 = np.load(r4_dir / "raw_outputs.npz")
    z5 = np.load(r4_dir / "r5_outputs.npz")
    items = [
        (ref_lbl, ref_p, ref_q),
        ("R0 SLERP", r0_p, r0_q),
        ("R1 PCHIP", r1_p, r1_q),
        ("R2 PureNoise", z2["global_positions"][:60], z2["local_rotations"][:60]),
        ("R4 PCHIP+Reflow", z4["global_positions"][:60], z4["local_rotations"][:60]),
        ("R5 +KinCorr", z5["global_positions"][:60], z5["local_rotations"][:60]),
    ]
    W = w * len(items)
    H = h + 28
    out_mp4 = VID_DIR / f"{out_name}.mp4"
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    obs_set = set(obs)
    sheet_frames = [0, 15, 29, 35, 45, 59] if task_tag.startswith("G") else [0, 12, 24, 36, 48, 59]
    sheet_rows = []
    for t in range(60):
        canvas = np.full((H, W, 3), 255, dtype=np.uint8)
        cxz = (ref_p[t, 0, 0], ref_p[t, 0, 2])
        for i, (lbl, pp, qq) in enumerate(items):
            cell = render_xbot_frame(pp[t], qq[t], parents, lbs, w, h, yaw_deg=22.0, center_xz=cxz)
            canvas[28:28 + h, i * w:(i + 1) * w] = cell
            hdr_col = (38, 46, 62) if t in obs_set else (112, 52, 46)
            cv2.rectangle(canvas, (i * w, 0), ((i + 1) * w, 28), hdr_col, -1)
            cv2.putText(canvas, lbl, (i * w + 7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (i * w, 0), (i * w, H), (220, 220, 220), 1)
        st = "OBS" if t in obs_set else "GAP/UNK"
        cv2.putText(canvas, f"{cid} [{task_tag}] f={t:02d}/59 ({st})", (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
        vw.write(canvas)
        if t in sheet_frames:
            sheet_rows.append(canvas)
    vw.release()
    cv2.imwrite(str(SHEET_DIR / f"{out_name}_sheet.jpg"), np.vstack(sheet_rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[Video] {out_mp4.name} ({out_mp4.stat().st_size // 1024} KB)")


def main():
    lbs = load_lbs_cache()
    cases = [
        ("S03_left_arm_raise", "dev", "K3_9", make_keyframe_indices(9, 60), "R4_pchip_low075"),
        ("N01_walk", "dev", "G3_30", make_gap_observed_indices(30, 60)[0], "R4_pchip_low075"),
        ("N03_jump", "dev", "K3_9", make_keyframe_indices(9, 60), "R4_pchip_low075"),
        ("N06_arm_swing_step", "dev", "G3_30", make_gap_observed_indices(30, 60)[0], "R4_pchip_high025"),
        ("N07_run", "test", "G4_45", make_gap_observed_indices(45, 60)[0], "R4_pchip_t075"),
        ("N12_punch_kick", "test", "G3_30", make_gap_observed_indices(30, 60)[0], "R4_pchip_t075"),
    ]
    for cid, split_sub, tk, obs, r4_tag in cases:
        base = EXP / "runs/refinement" / split_sub / cid
        r2_d = base / f"{tk}_R2_pure_noise_s42"
        r4_d = base / f"{tk}_{r4_tag}_s42"
        if r2_d.exists() and r4_d.exists():
            render_strip(cid, split_sub, tk, obs, r2_d, r4_d, f"{cid}_{tk}_refinement", lbs)


if __name__ == "__main__":
    main()
