#!/usr/bin/env python3
"""Render synchronized side-by-side comparison videos (Source | M1..M7) using X-Bot 52-joint skinned mesh.

Uses exact Linear Blend Skinning (LBS) in NumPy + C++ Z-buffer rasterizer (`raster.so`)
for unified front camera view, unified ground line, exact 30 FPS timeline, and blazing speed!
"""
import ctypes as ct
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
SRC = Path("/mnt/d/Projects/SSH/ican/Input_Videos/Simple_Test")
RASTER_SO = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/scripts/raster.so")

M = ct.CDLL(str(RASTER_SO)).raster
M.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int]

PANELS = [
    ("M1_dancingbox_full_s42", "M1 DBox s42"),
    ("M2_unimate_dense_full_s42", "M2 UniDense s42"),
    ("M3_unimate_sparse_full_s42", "M3 UniSparse s42"),
    ("M4_mocapanything_v2", "M4 MAV2"),
    ("M5_direct_ik", "M5 Direct IK"),
    ("M6_linear", "M6 Linear"),
    ("M7_smooth", "M7 Smooth"),
]


def load_lbs_cache():
    z = np.load(EXP / "intermediate/xbot_lbs_cache.npz")
    rest_v = z["rest_verts"].astype(np.float64)    # (V, 3) Blender Z-up
    faces = np.ascontiguousarray(z["faces"], dtype=np.int32)
    colors = np.ascontiguousarray(z["colors"][:, ::-1], dtype=np.uint8)  # RGB -> BGR for OpenCV
    weights = z["weights"].astype(np.float64)      # (V, 52)
    rest_mats = z["rest_mats"].astype(np.float64)  # (52, 4, 4)
    # Build Y-up -> Blender Z-up alignment from cond.npy
    rig = np.load("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy", allow_pickle=True).item()["XBot52"]
    orig = np.asarray(rig["tpos_first_frame"], dtype=np.float64)
    dest = rest_mats[:, :3, 3]
    u, s, vt = np.linalg.svd((orig - orig.mean(0)).T @ (dest - dest.mean(0)))
    basis = u @ vt
    if np.linalg.det(basis) < 0:
        u[:, -1] *= -1
        basis = u @ vt
    sc = float(s.sum() / ((orig - orig.mean(0)) ** 2).sum())
    off = dest.mean(0) - sc * orig.mean(0) @ basis
    # Filter top-4 weights per vertex for speed!
    top4 = np.argsort(-weights, axis=1)[:, :4]
    topw = np.take_along_axis(weights, top4, axis=1)
    topw /= np.maximum(topw.sum(axis=1, keepdims=True), 1e-8)
    # Transform rest_mats inverse
    inv_rest = np.linalg.inv(rest_mats)
    return rest_v, faces, colors, top4, topw, rest_mats, inv_rest, basis, sc, off


def render_xbot_frame(pos_t, lrot_t, parents, lbs, w, h, yaw_deg=10.0, height_scale=1.0):
    rest_v, faces, colors, top4, topw, rest_mats, inv_rest, basis, sc, off = lbs
    J = len(parents)
    # Global Y-up rotations
    grot = np.empty((J, 3, 3), dtype=np.float64)
    for j in range(J):
        r = Rotation.from_quat(lrot_t[j, [1, 2, 3, 0]]).as_matrix()
        p = int(parents[j])
        grot[j] = r if p < 0 else grot[p] @ r
    # Map Y-up -> Blender Z-up skinning matrices (4x4)
    M_cur = np.zeros((J, 4, 4), dtype=np.float64)
    qs = basis.T
    for j in range(J):
        M_cur[j, :3, :3] = qs @ grot[j] @ qs.T @ rest_mats[j, :3, :3]
        M_cur[j, :3, 3] = sc * pos_t[j] @ basis + off
        M_cur[j, 3, 3] = 1.0
    skin = M_cur @ inv_rest  # (J, 4, 4)

    # Sparse LBS per vertex (top-4 influences)
    V = len(rest_v)
    vh = np.concatenate([rest_v, np.ones((V, 1))], axis=1)
    out_v = np.zeros((V, 3), dtype=np.float64)
    for k in range(4):
        idx = top4[:, k]
        wk = topw[:, k:k+1]
        out_v += wk * np.einsum("vij,vj->vi", skin[idx, :3, :], vh)

    # Project Blender Z-up front view (+X=left, -Y=front, +Z=up? Use basis columns!)
    # In Y-up: +X = character LEFT, +Y = UP, +Z = FRONT! Convert out_v back to Y-up for clean camera projection:
    v_yup = (out_v - off) @ basis.T / sc
    # Camera slightly turned (yaw_deg) around +Y for subtle 3D depth
    ang = np.deg2rad(yaw_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    # Screen X = +X (wait: viewer sees character FRONT, so character LEFT (+X) is on viewer's RIGHT (+u)!)
    vx = v_yup[:, 0] * ca + v_yup[:, 2] * sa
    vy = v_yup[:, 1]
    vz = -v_yup[:, 0] * sa + v_yup[:, 2] * ca  # depth (+Z = closer to viewer)

    # Center horizontally on rest X=0, ground line Y=0 -> y_px = h - 26
    scale = (h * 0.68) / 1.70 * height_scale
    u = vx * scale + w * 0.5
    v = (h - 28) - vy * scale
    verts_proj = np.ascontiguousarray(np.column_stack([u, v, vz * scale]), dtype=np.float32)

    img = np.full((h, w, 3), 244, dtype=np.uint8)
    # Ground line
    cv2.line(img, (0, h - 28), (w, h - 28), (205, 205, 205), 1)
    M(verts_proj.ctypes.data, faces.ctypes.data, colors.ctypes.data, len(faces), img.ctypes.data, w, h)
    return img


def render_video(vn, vcfg, lbs, w=280, h=320):
    cap = cv2.VideoCapture(str(SRC / vcfg["file"]))
    nb = int(vcfg["nb_frames"])
    wlo, whi = vcfg["unimate_window"]
    out_dir = EXP / "comparisons"
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    (out_dir / "contact_sheets").mkdir(parents=True, exist_ok=True)

    loaded = []
    for folder, title in PANELS:
        mp = EXP / "animations" / vn / folder / "motion.npz"
        if mp.exists():
            z = np.load(mp)
            loaded.append((folder, title, z["global_positions"], z["local_rotations"], z["parents"]))

    n_cols = 1 + len(loaded)
    # Save as mp4v (universal OpenCV) then transcode or use avc1/mp4v
    out_mp4 = out_dir / "videos" / f"{vn}_comparison.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w * n_cols, h))
    assert writer.isOpened()

    # Pick 6 evenly spaced keyframes for static contact sheet
    kf_set = sorted(set([0, nb // 5, 2 * nb // 5, 3 * nb // 5, 4 * nb // 5, nb - 1]))
    kf_rows = []
    first_mid_row = None

    for t in range(nb):
        ok, fr = cap.read()
        if not ok:
            break
        # Crop center-ish around mannequin (preserving 16:9 aspect -> letterbox cleanly into w x h)
        src_panel = np.full((h, w, 3), 244, dtype=np.uint8)
        fh, fw = fr.shape[:2]
        # Crop horizontal strip covering mannequin + tpose arms
        cx0, cx1 = int(fw * 0.22), int(fw * 0.78)
        sub = fr[:, cx0:cx1]
        sh, sw = sub.shape[:2]
        sc_f = min(w / sw, (h - 28) / sh)
        nw, nh = int(round(sw * sc_f)), int(round(sh * sc_f))
        rsz = cv2.resize(sub, (nw, nh))
        ox, oy = (w - nw) // 2, (h - 28 - nh) // 2
        src_panel[oy:oy + nh, ox:ox + nw] = rsz
        cv2.putText(src_panel, "Source Video", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        win_tag = " [WIN60]" if wlo <= t < whi else ""
        cv2.putText(src_panel, f"S{t:03d} {t/30:.2f}s{win_tag}", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)

        row_panels = [src_panel]
        for folder, title, gpos, lrot, parents in loaded:
            im = render_xbot_frame(gpos[t], lrot[t], parents, lbs, w, h)
            cv2.putText(im, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)
            row_panels.append(im)
        strip = np.hstack(row_panels)
        writer.write(strip)
        if t in kf_set:
            kf_rows.append(strip)
        if t == nb // 2:
            first_mid_row = strip

    cap.release()
    writer.release()
    if kf_rows:
        cv2.imwrite(str(out_dir / "contact_sheets" / f"{vn}_keyframes.jpg"), np.vstack(kf_rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[Render] {vn}: {nb} frames -> {out_mp4} ({len(loaded)} methods)", flush=True)
    return out_mp4, first_mid_row


def main():
    cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))
    lbs = load_lbs_cache()
    out_paths = []
    mid_strips = []
    for vn, vcfg in cfg["videos"].items():
        mp4, mid = render_video(vn, vcfg, lbs)
        out_paths.append(mp4)
        if mid is not None:
            mid_strips.append(mid)

    # Save one combined overview grid contact sheet (all 6 videos at mid-frame!)
    if mid_strips:
        cv2.imwrite(str(EXP / "comparisons/contact_sheets/ALL6_midframe_overview.jpg"), np.vstack(mid_strips), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Concatenate all 6 comparison videos into one summary_overview.mp4 (with title card frames!)
    first_cap = cv2.VideoCapture(str(out_paths[0]))
    ow = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first_cap.release()
    sum_p = EXP / "comparisons/summary_overview.mp4"
    sw = cv2.VideoWriter(str(sum_p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (ow, oh))
    for vn, mp4 in zip(cfg["videos"].keys(), out_paths):
        # 20-frame dark title slate
        slate = np.full((oh, ow, 3), 24, dtype=np.uint8)
        cv2.putText(slate, f"{vn}  |  {cfg['videos'][vn]['init_pose']}  |  {cfg['videos'][vn]['prompt']}", (40, oh // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
        for _ in range(20):
            sw.write(slate)
        c = cv2.VideoCapture(str(mp4))
        while True:
            ok, fr = c.read()
            if not ok:
                break
            sw.write(fr)
        c.release()
    sw.release()
    print(f"[Render] Wrote combined overview video: {sum_p}", flush=True)


if __name__ == "__main__":
    main()
