#!/usr/bin/env python3
"""Render synchronized comparison videos & contact sheets for 20261221-box2topx-r01 (run in s1bbox env with cv2)."""
import ctypes as ct
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"
UNI = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01"
PREV = ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01"
PRIOR = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01"
RASTER_SO = ROOT / "experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/scripts/raster.so"

VID_DIR = EXP / "comparisons/videos"
SHEET_DIR = EXP / "comparisons/contact_sheets"
VID_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(UNI / "scripts"))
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


def render_strip(title, items, parents, obs_set, ref_pos, out_name, lbs, w=230, h=280):
    T = min(len(x[1]) for x in items)
    W = w * len(items)
    H = h + 28
    out_mp4 = VID_DIR / f"{out_name}.mp4"
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    idxs = np.linspace(0, T - 1, min(6, T)).round().astype(int).tolist()
    sheet_rows = []
    for t in range(T):
        canvas = np.full((H, W, 3), 255, dtype=np.uint8)
        cxz = (ref_pos[t, 0, 0], ref_pos[t, 0, 2])
        for i, (lbl, pp, qq) in enumerate(items):
            cell = render_xbot_frame(pp[t], qq[t], parents, lbs, w, h, yaw_deg=22.0, center_xz=cxz)
            canvas[28:28 + h, i * w:(i + 1) * w] = cell
            hdr_col = (38, 46, 62) if t in obs_set else (112, 52, 46)
            cv2.rectangle(canvas, (i * w, 0), ((i + 1) * w, 28), hdr_col, -1)
            cv2.putText(canvas, lbl, (i * w + 6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (i * w, 0), (i * w, H), (220, 220, 220), 1)
        st = "OBS" if t in obs_set else "UNK"
        cv2.putText(canvas, f"{title} f={t:03d}/{T-1:03d} ({st})", (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
        vw.write(canvas)
        if t in idxs:
            sheet_rows.append(canvas)
    vw.release()
    cv2.imwrite(str(SHEET_DIR / f"{out_name}_sheet.jpg"), np.vstack(sheet_rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[Video] {out_mp4.name} ({out_mp4.stat().st_size // 1024} KB)")


def load_ref(cid):
    if cid.startswith("S"):
        z = np.load(PREV / "features/encoded" / f"{cid}.npz")
        return z["gt_global_positions"][:60], z["gt_local_rotations"][:60], z["parents"].astype(np.int32), z["tpos_offsets"].astype(np.float64), "Digital GT"
    if cid.startswith("N"):
        z = np.load(UNI / "inputs/natural_motion" / f"{cid}.npz")
        return z["global_positions"][:60], z["local_rotations"][:60], z["parents"].astype(np.int32), z["tpos_offsets"].astype(np.float64), "D3 Nat Ref"
    z = np.load(PRIOR / "animations" / cid / "M5_direct_ik_win60/motion.npz")
    return z["global_positions"][:60], z["local_rotations"][:60], z["parents"].astype(np.int32), z["tpos_offsets"].astype(np.float64), "M5 IK Proxy"


def main():
    lbs = load_lbs_cache()
    t_tag = json.loads((EXP / "metrics/frozen_t_start.json").read_text())["t_tag"] if (EXP / "metrics/frozen_t_start.json").exists() else "t075"

    # 1) Held-out 60f comparison strips (Ref | PCHIP | UniMate R4 | TopX T3 | TopX T4 | TopX T4+R5)
    for cid, cond, obs, uni_r4 in [
        ("N07_run", "K3_9", make_keyframe_indices(9, 60), UNI / "runs/refinement/test/N07_run/K3_9_R4_pchip_t075_s42/raw_outputs.npz"),
        ("N07_run", "G4_45", make_gap_observed_indices(45, 60)[0], UNI / "runs/refinement/test/N07_run/G4_45_R4_pchip_t075_s42/raw_outputs.npz"),
        ("N12_punch_kick", "G3_30", make_gap_observed_indices(30, 60)[0], UNI / "runs/refinement/test/N12_punch_kick/G3_30_R4_pchip_t075_s42/raw_outputs.npz"),
    ]:
        ref_p, ref_q, parents, offsets, ref_lbl = load_ref(cid)
        p_p, p_q = interp_pose_sequence(ref_q, ref_p[:, 0], obs, "pchip", offsets, parents)
        t3_p = EXP / f"runs/stage4_60f/test/{cid}_{cond}_T3_pure_noise_s42.npz"
        t4_p = EXP / f"runs/stage4_60f/test/{cid}_{cond}_T4_pchip_{t_tag}_s42.npz"
        t5_p = EXP / f"runs/stage4_60f/test/{cid}_{cond}_T4_pchip_{t_tag}_s42_R5.npz"
        if not (uni_r4.exists() and t3_p.exists() and t4_p.exists()):
            continue
        zu, z3, z4, z5 = np.load(uni_r4), np.load(t3_p), np.load(t4_p), np.load(t5_p)
        items = [
            (ref_lbl, ref_p, ref_q),
            ("B2 PCHIP", p_p, p_q),
            ("U2 UniMate R4", zu["global_positions"][:60], zu["local_rotations"][:60]),
            ("T3 TopX Sparse", z3["global_positions"][:60], z3["local_rotations"][:60]),
            (f"T4 TopX {t_tag}", z4["global_positions"][:60], z4["local_rotations"][:60]),
            ("T4+R5", z5["global_positions"][:60], z5["local_rotations"][:60]),
        ]
        render_strip(f"{cid} [{cond}]", items, parents, set(obs), ref_p, f"{cid}_{cond}_box2topx", lbs)

    # 2) Long-sequence Simple_Test strips (M5 Proxy | PCHIP | UniMate M3 Stitched | TopX T3 | TopX T4)
    for cid in ("standing-lifting_arm", "standing-arm-elbow", "tpose-arms"):
        m5_p = PRIOR / "animations" / cid / "M5_direct_ik/motion.npz"
        m3_p = PRIOR / "animations" / cid / "M3_unimate_sparse_full_s42/motion.npz"
        t3_p = EXP / f"runs/stage5_longseq/{cid}_T3_topx_sparse_s42.npz"
        t4_p = EXP / f"runs/stage5_longseq/{cid}_T4_topx_pchip_{t_tag}_s42.npz"
        if not (m5_p.exists() and m3_p.exists() and t3_p.exists() and t4_p.exists()):
            continue
        zm5, zm3, z3, z4 = np.load(m5_p), np.load(m3_p), np.load(t3_p), np.load(t4_p)
        rpos, rquat = zm5["global_positions"].astype(np.float64), zm5["local_rotations"].astype(np.float64)
        parents, offsets = zm5["parents"].astype(np.int32), zm5["tpos_offsets"].astype(np.float64)
        T = len(rpos)
        kfs = list(range(0, T, 8))
        if kfs[-1] != T - 1:
            kfs.append(T - 1)
        p_p, p_q = interp_pose_sequence(rquat, rpos[:, 0], kfs, "pchip", offsets, parents)
        items = [
            ("M5 IK Proxy", rpos, rquat),
            ("B2 PCHIP", p_p, p_q),
            ("U M3 Stitched", zm3["global_positions"][:T], zm3["local_rotations"][:T]),
            ("T3 TopX 1-Win", z3["global_positions"][:T], z3["local_rotations"][:T]),
            (f"T4 TopX {t_tag}", z4["global_positions"][:T], z4["local_rotations"][:T]),
        ]
        render_strip(f"{cid} [FULL {T}f]", items, parents, set(kfs), rpos, f"{cid}_full_longseq_box2topx", lbs)


if __name__ == "__main__":
    main()
