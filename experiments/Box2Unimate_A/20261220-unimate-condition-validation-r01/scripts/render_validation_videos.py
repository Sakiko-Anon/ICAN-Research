#!/usr/bin/env python3
"""Render synchronized comparison videos for 20261220-unimate-condition-validation-r01.

Reuses X-Bot 52-joint LBS rest mesh cache & C++ Z-buffer rasterizer (`raster.so`)
for crisp 30 FPS side-by-side comparison of:
  - Dense:  Ref (GT / M5) | A0 Hist | A1 PosOnly | A2 RotOnly | A3 Pos+Rot | A5 FullPose
  - Sparse: Ref (GT / M5) | A0 Sparse | A3 Sparse | A5 Sparse | M6 SLERP | M7 PCHIP
"""
import ctypes as ct
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01")
PRIOR = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
RASTER_SO = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/scripts/raster.so")
VID_DIR = EXP / "comparisons/videos"
SHEET_DIR = EXP / "comparisons/contact_sheets"
VID_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR.mkdir(parents=True, exist_ok=True)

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


def render_xbot_frame(pos_t, lrot_t, parents, lbs, w, h, yaw_deg=10.0):
    rest_v, faces, colors, top4, topw, rest_mats, inv_rest, basis, sc, off = lbs
    J = len(parents)
    grot = np.empty((J, 3, 3), dtype=np.float64)
    for j in range(J):
        r = Rotation.from_quat(lrot_t[j, [1, 2, 3, 0]]).as_matrix()
        p = int(parents[j])
        grot[j] = r if p < 0 else grot[p] @ r
    M_cur = np.zeros((J, 4, 4), dtype=np.float64)
    qs = basis.T
    for j in range(J):
        M_cur[j, :3, :3] = qs @ grot[j] @ qs.T @ rest_mats[j, :3, :3]
        M_cur[j, :3, 3] = sc * pos_t[j] @ basis + off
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
    scale = (h * 0.68) / 1.70
    u = vx * scale + w * 0.5
    v = (h - 28) - vy * scale
    verts_proj = np.ascontiguousarray(np.column_stack([u, v, vz * scale]), dtype=np.float32)
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.line(img, (0, h - 28), (w, h - 28), (205, 205, 205), 1)
    M(verts_proj.ctypes.data, faces.ctypes.data, colors.ctypes.data, len(faces), img.ctypes.data, w, h)
    return img


def load_ref(cid, ds):
    if ds == "synthetic_gt":
        z = np.load(EXP / "features/encoded" / f"{cid}.npz")
        return z["gt_global_positions"][:60], z["gt_local_rotations"][:60], z["parents"].astype(np.int32), "Digital GT"
    rm = json.loads((EXP / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))[cid]
    z = np.load(rm["M5_win60_motion_npz"])
    return z["global_positions"][:60], z["local_rotations"][:60], z["parents"].astype(np.int32), "M5 Direct IK"


def render_strip(cid, ds, mode, panels, out_name, lbs, w=240, h=290):
    ref_p, ref_q, parents, ref_lbl = load_ref(cid, ds)
    items = [(ref_lbl, ref_p, ref_q)]
    for lbl, path in panels:
        z = np.load(path)
        items.append((lbl, z["global_positions"][:60], z["local_rotations"][:60]))

    W = w * len(items)
    H = h + 28
    raw_mp4 = VID_DIR / f"{out_name}_raw.mp4"
    final_mp4 = VID_DIR / f"{out_name}.mp4"
    vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))

    sheet_frames = [0, 15, 30, 45, 59]
    sheet_rows = []
    for t in range(60):
        canvas = np.full((H, W, 3), 255, dtype=np.uint8)
        for i, (lbl, pp, qq) in enumerate(items):
            cell = render_xbot_frame(pp[t], qq[t], parents, lbs, w, h, yaw_deg=10.0)
            canvas[28:28 + h, i * w:(i + 1) * w] = cell
            cv2.rectangle(canvas, (i * w, 0), ((i + 1) * w, 28), (38, 46, 62), -1)
            cv2.putText(canvas, lbl, (i * w + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (i * w, 0), (i * w, H), (220, 220, 220), 1)
        cv2.putText(canvas, f"{cid} [{mode}] f={t:02d}/59", (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
        vw.write(canvas)
        if t in sheet_frames:
            sheet_rows.append(canvas)
    vw.release()
    # Transcode to browser/Feishu-compatible H.264 if ffmpeg is present
    import shutil, subprocess
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(final_mp4)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        raw_mp4.unlink(missing_ok=True)
    else:
        raw_mp4.rename(final_mp4)
    sheet = np.vstack(sheet_rows)
    cv2.imwrite(str(SHEET_DIR / f"{out_name}_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[Video] {final_mp4.name} ({final_mp4.stat().st_size // 1024} KB)")
    return final_mp4


def main():
    lbs = load_lbs_cache()
    real_m = json.loads((EXP / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))
    showcase = [
        ("S02_standing_idle", "synthetic_gt"),
        ("S03_left_arm_raise", "synthetic_gt"),
        ("S06_right_leg_knee", "synthetic_gt"),
        ("standing-idle", "real_mocap_m5ref"),
        ("standing-lifting_arm", "real_mocap_m5ref"),
        ("standing-leg-knee", "real_mocap_m5ref"),
        ("tpose-arms", "real_mocap_m5ref"),
    ]
    all_vids = []
    for cid, ds in showcase:
        ab_dir = EXP / "runs/ablations" / cid
        dense_panels = [
            ("A0 Hist s42", ab_dir / "A0_dense_s42/outputs.npz"),
            ("A1 PosOnly s42", ab_dir / "A1_dense_s42/outputs.npz"),
            ("A2 RotOnly s42", ab_dir / "A2_dense_s42/outputs.npz"),
            ("A3 Pos+Rot s42", ab_dir / "A3_dense_s42/outputs.npz"),
            ("A5 FullPose s42", ab_dir / "A5_dense_s42/outputs.npz"),
        ]
        all_vids.append(render_strip(cid, ds, "dense", dense_panels, f"{cid}_dense_ablation", lbs))

        if ds == "synthetic_gt":
            m6_p = EXP / "runs/baselines" / cid / "M6_linear_sparse/motion.npz"
            m7_p = EXP / "runs/baselines" / cid / "M7_smooth_sparse/motion.npz"
        else:
            m6_p = Path(real_m[cid]["M6_win60_motion_npz"])
            m7_p = Path(real_m[cid]["M7_win60_motion_npz"])
        sparse_panels = [
            ("A0 Sparse s42", ab_dir / "A0_sparse_s42/outputs.npz"),
            ("A3 Sparse s42", ab_dir / "A3_sparse_s42/outputs.npz"),
            ("A5 Sparse s42", ab_dir / "A5_sparse_s42/outputs.npz"),
            ("M6 SLERP", m6_p),
            ("M7 PCHIP", m7_p),
        ]
        all_vids.append(render_strip(cid, ds, "sparse", sparse_panels, f"{cid}_sparse_vs_interp", lbs))

    # Build summary highlight reel (dense ablation for S03, S06, standing-lifting_arm, tpose-arms)
    import shutil, subprocess
    picks = [
        VID_DIR / "S03_left_arm_raise_dense_ablation.mp4",
        VID_DIR / "S03_left_arm_raise_sparse_vs_interp.mp4",
        VID_DIR / "standing-lifting_arm_dense_ablation.mp4",
        VID_DIR / "tpose-arms_dense_ablation.mp4",
    ]
    concat_txt = VID_DIR / "concat_summary.txt"
    concat_txt.write_text("\n".join(f"file '{p.name}'" for p in picks), encoding="utf-8")
    summary_mp4 = VID_DIR / "summary_validation_reel.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(summary_mp4)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        concat_txt.unlink(missing_ok=True)
        print(f"[Video] {summary_mp4.name} ({summary_mp4.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
