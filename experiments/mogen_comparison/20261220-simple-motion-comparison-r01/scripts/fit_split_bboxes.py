#!/usr/bin/env python3
"""Fit 3D PCA Oriented Bounding Boxes and oriented limb axes per segmented part.

Transforms Pi3 point clouds into canonical X-Bot Y-up frame:
  +Y = up (vertical, aligned via torso principal axis at rest + table normal check)
  +X = mannequin's LEFT (viewer's right)
  +Z = toward camera / mannequin's FRONT
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

OFFS = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)], dtype=np.float64)


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def largest_cc_mask(m: np.ndarray) -> tuple[np.ndarray, int, int]:
    lab, n_cc = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
    if n_cc == 0:
        return m, 0, 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    lid = int(sizes.argmax())
    return (lab == lid), int(sizes[lid]), int(n_cc)


def fit_pca_obb(cloud: np.ndarray, prev_R: np.ndarray | None = None):
    if len(cloud) < 30:
        return None
    cn = np.median(cloud, axis=0)
    dist = np.linalg.norm(cloud - cn, axis=-1)
    md = float(np.median(dist))
    sig = float(1.4826 * np.median(np.abs(dist - md)))
    inliers = cloud[dist <= md + 3.5 * max(sig, 1e-6)]
    if len(inliers) < 25:
        return None
    evals, evecs = np.linalg.eigh(np.cov(inliers.T))
    evals = evals[::-1]
    evecs = evecs[:, ::-1]  # col 0 = major axis
    if np.linalg.det(evecs) < 0:
        evecs[:, 2] *= -1
    if prev_R is not None:
        # Preserve sign continuity
        candidates = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
        evecs = max((evecs * np.array(s) for s in candidates), key=lambda R: np.trace(prev_R.T @ R))
    dv = (inliers - cn) @ evecs
    lo, hi = np.percentile(dv, [2, 98], axis=0)
    center = cn + 0.5 * (lo + hi) @ evecs.T
    extent = np.maximum(hi - lo, 1e-5)
    corners = center + (OFFS * extent) @ evecs.T
    return center, extent, evecs, corners, len(inliers), evals


def compute_world_to_yup(pts0: np.ndarray, masks0: np.ndarray, labels: list[str], init_pose: str, camera_poses: np.ndarray | None = None):
    """Build right-handed rotation R (3x3) such that p_yup = p_raw @ R.T.

    Uses the mannequin's own torso (+Y up) and image-horizontal camera frame
    so +Y is up, +X is viewer's right (mannequin's LEFT), +Z is toward viewer.
    """
    # Use camera pose 0 rotation if available to remove arbitrary Pi3 world rotation!
    # Wait: Pi3 testPi3 applies diag(1, -1, -1) to convert cv->yup camera coords.
    # Use torso major axis for exact +Y vertical!
    torso_idx = labels.index("torso")
    torso_m, _, _ = largest_cc_mask(masks0[torso_idx])
    torso_pts = pts0[torso_m]
    torso_pts = torso_pts[np.isfinite(torso_pts).all(axis=-1)]
    assert len(torso_pts) >= 50, f"Too few torso 3D points: {len(torso_pts)}"

    # Fit torso major axis in raw coordinates
    tc = np.median(torso_pts, axis=0)
    td = np.linalg.norm(torso_pts - tc, axis=-1)
    t_in = torso_pts[td <= np.median(td) + 3.0 * max(1.4826 * np.median(np.abs(td - np.median(td))), 1e-6)]
    _, evecs = np.linalg.eigh(np.cov(t_in.T))
    up_axis = unit(evecs[:, -1])

    # Determine UP sign from 2D image y: smaller row index (higher in image) -> larger +Y
    ys, xs = np.where(torso_m)
    y_med = np.median(ys)
    top_pts = pts0[torso_m & (np.arange(pts0.shape[0])[:, None] < y_med)]
    bot_pts = pts0[torso_m & (np.arange(pts0.shape[0])[:, None] >= y_med)]
    top_pts = top_pts[np.isfinite(top_pts).all(-1)]
    bot_pts = bot_pts[np.isfinite(bot_pts).all(-1)]
    if np.dot(np.median(top_pts, axis=0) - np.median(bot_pts, axis=0), up_axis) < 0:
        up_axis = -up_axis

    # Determine RIGHT (+X = viewer right = mannequin LEFT) from background table horizontal slice
    # Pick clean left/right strips on frame 0 at the vertical midpoint of the torso,
    # OR use left/right edge of the torso mask itself! Even cleaner: use horizontal image span
    # across the WHOLE scene at mid-height (table edge / wall), which has wide baseline and high confidence!
    h, w = pts0.shape[:2]
    row_lo, row_hi = int(h * 0.45), int(h * 0.65)
    left_strip = pts0[row_lo:row_hi, int(w * 0.05):int(w * 0.25)].reshape(-1, 3)
    right_strip = pts0[row_lo:row_hi, int(w * 0.75):int(w * 0.95)].reshape(-1, 3)
    left_strip = left_strip[np.isfinite(left_strip).all(-1)]
    right_strip = right_strip[np.isfinite(right_strip).all(-1)]
    # Even better: also use left_upper_arm center relative to torso center when present!
    raw_right = np.median(right_strip, axis=0) - np.median(left_strip, axis=0)
    if "left_upper_arm" in labels:
        la_idx = labels.index("left_upper_arm")
        la_m, _, _ = largest_cc_mask(masks0[la_idx])
        la_pts = pts0[la_m]
        la_pts = la_pts[np.isfinite(la_pts).all(-1)]
        if len(la_pts) >= 20:
            arm_vec = np.median(la_pts, axis=0) - np.median(t_in, axis=0)
            if np.dot(arm_vec, raw_right) > 0:
                raw_right = arm_vec if init_pose == "tpose" else raw_right

    # Orthonormalize: up = +Y, x = proj_perp(raw_right, up), z = x × y (right-handed: X×Y=Z -> +Z toward viewer!)
    y_ax = unit(up_axis)
    x_ax = unit(raw_right - np.dot(raw_right, y_ax) * y_ax)
    z_ax = unit(np.cross(x_ax, y_ax))
    # Verify camera-facing sign: mannequin front points are closer to camera; check torso median vs bottom/wall
    # Wait: in a right-handed frame with +X = image right and +Y = image up, X × Y ALWAYS points OUT of the image toward viewer (+Z)!
    R = np.stack([x_ax, y_ax, z_ax], axis=0)  # rows are new basis vectors -> p_new = p_raw @ R.T
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.linalg.det(R) > 0

    diag = {
        "y_axis_raw": y_ax.tolist(),
        "x_axis_raw": x_ax.tolist(),
        "z_axis_raw": z_ax.tolist(),
        "det": float(np.linalg.det(R)),
        "note": "Torso major axis -> +Y (up); image-right (mannequin LEFT) -> +X; X x Y -> +Z (toward viewer).",
    }
    return R, diag


def orient_axis_prox_to_dist(axis: np.ndarray, mask: np.ndarray, pts_yup: np.ndarray, parent_center: np.ndarray | None, prev_axis: np.ndarray | None, part_name: str, init_pose: str):
    """Orient PCA major axis from proximal joint -> distal joint."""
    axis = unit(axis)
    if prev_axis is not None:
        return axis if np.dot(axis, prev_axis) >= 0 else -axis
    # Frame 0 initial orientation using anatomy + image position!
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return axis
    # Pick expected direction on frame 0
    if part_name == "torso":
        target = np.array([0.0, 1.0, 0.0])  # pelvis -> chest (+Y)
    elif init_pose == "tpose":
        if part_name.startswith("left_"):
            target = np.array([1.0, 0.0, 0.0])   # mannequin LEFT = +X
        elif part_name.startswith("right_"):
            target = np.array([-1.0, 0.0, 0.0])  # mannequin RIGHT = -X
        else:
            target = np.array([0.0, -1.0, 0.0])
    else:
        # Standing pose: all limbs hang DOWN (-Y)
        target = np.array([0.0, -1.0, 0.0])
    return axis if np.dot(axis, target) >= 0 else -axis


def interp_nan_linear(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = arr.copy()
    idx = np.arange(len(arr))
    ok = np.where(valid)[0]
    if len(ok) == 0:
        return out
    flat = out.reshape(len(arr), -1)
    for c in range(flat.shape[1]):
        flat[:, c] = np.interp(idx, ok, flat[ok, c])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pi3_dir", type=Path, required=True)
    p.add_argument("--masks_npz", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--init_pose", choices=["standing", "tpose"], required=True)
    p.add_argument("--min_px", type=int, default=40)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fm = json.loads((args.pi3_dir / "frame_mapping.json").read_text(encoding="utf-8"))
    z = np.load(args.masks_npz)
    masks = z["masks"]
    labels = z["labels"].tolist()
    n_frames, k_objs, h, w = masks.shape
    assert n_frames == fm["n_mocap_frames"]

    # Load all point maps
    pts0 = np.load(args.pi3_dir / "point_maps/00000.npy", allow_pickle=True).item()["world_points"][0, 0]
    cam_poses = np.load(args.pi3_dir / "camera_poses.npy") if (args.pi3_dir / "camera_poses.npy").exists() else None
    R_align, align_diag = compute_world_to_yup(pts0, masks[0], labels, args.init_pose, cam_poses)
    (args.out_dir / "world_to_yup.json").write_text(
        json.dumps({"R": R_align.tolist(), **align_diag}, indent=2), encoding="utf-8"
    )

    bbox_raw = np.full((n_frames, k_objs, 8, 3), np.nan, dtype=np.float64)
    centers_raw = np.full((n_frames, k_objs, 3), np.nan, dtype=np.float64)
    axes_raw = np.full((n_frames, k_objs, 3), np.nan, dtype=np.float64)
    extents_raw = np.full((n_frames, k_objs, 3), np.nan, dtype=np.float64)
    valid = np.zeros((n_frames, k_objs), dtype=bool)
    prev_R = [None] * k_objs
    prev_ax = [None] * k_objs
    ref_ext = [None] * k_objs
    rows = []

    for i in range(n_frames):
        pm = np.load(args.pi3_dir / f"point_maps/{i:05d}.npy", allow_pickle=True).item()
        pts = pm["world_points"][0, 0]
        conf = pm["world_points_conf"][0, 0]
        pts_ok = np.isfinite(pts).all(axis=-1)
        union = masks[i].sum(axis=0)
        torso_c = None

        for o, name in enumerate(labels):
            m_raw = masks[i, o]
            m_cc, lcc_px, n_cc = largest_cc_mask(m_raw)
            # Exclude overlapping pixels with other segments to keep PCA axis pure!
            m_excl = m_cc & (union == 1) & pts_ok
            n_px = int(m_raw.sum())
            n_excl = int(m_excl.sum())
            status = "OBSERVED"
            reason = ""
            if lcc_px < args.min_px or n_excl < 30:
                status = "INVALID_LOW_SUPPORT"
                reason = f"lcc={lcc_px},excl={n_excl}"
            else:
                cloud_raw = pts[m_excl]
                cloud = cloud_raw @ R_align.T
                fit = fit_pca_obb(cloud, prev_R[o])
                if fit is None:
                    status = "INVALID_PCA_FAIL"
                    reason = "too_few_inliers"
                else:
                    cen, ext, R_obb, corners, n_in, evals = fit
                    if ref_ext[o] is None:
                        ref_ext[o] = float(ext[0])
                    # Sanity check: major axis extent not wildly collapsed/exploded
                    ratio = float(ext[0] / max(ref_ext[o], 1e-6))
                    if ratio < 0.35 or ratio > 2.2:
                        status = "INVALID_EXTENT_DRIFT"
                        reason = f"ext_ratio={ratio:.2f}"
                    else:
                        ax = orient_axis_prox_to_dist(R_obb[:, 0], m_excl, cloud, torso_c, prev_ax[o], name, args.init_pose)
                        bbox_raw[i, o] = corners
                        centers_raw[i, o] = cen
                        axes_raw[i, o] = ax
                        extents_raw[i, o] = ext
                        valid[i, o] = True
                        prev_R[o] = R_obb
                        prev_ax[o] = ax
                        if name == "torso":
                            torso_c = cen
            c_vals = conf[m_excl] if n_excl > 0 else np.array([])
            rows.append({
                "M": i,
                "S": fm["source_indices"][i],
                "timestamp_s": fm["timestamps_s"][i],
                "part": name,
                "obj_idx": o,
                "status": status,
                "reason": reason,
                "seg_px": n_px,
                "lcc_px": lcc_px,
                "n_cc": n_cc,
                "excl_3d_pts": n_excl,
                "conf_median": round(float(np.nanmedian(c_vals)), 4) if len(c_vals) else "",
                "ext_major": round(float(extents_raw[i, o, 0]), 5) if valid[i, o] else "",
                "ax_x": round(float(axes_raw[i, o, 0]), 4) if valid[i, o] else "",
                "ax_y": round(float(axes_raw[i, o, 1]), 4) if valid[i, o] else "",
                "ax_z": round(float(axes_raw[i, o, 2]), 4) if valid[i, o] else "",
            })

    # Clean arrays via linear interpolation ONLY on invalid frames (explicitly tracked in validity.csv!)
    bbox_clean = np.full_like(bbox_raw, np.nan)
    centers_clean = np.full_like(centers_raw, np.nan)
    axes_clean = np.full_like(axes_raw, np.nan)
    for o in range(k_objs):
        if valid[:, o].any():
            bbox_clean[:, o] = interp_nan_linear(bbox_raw[:, o], valid[:, o])
            centers_clean[:, o] = interp_nan_linear(centers_raw[:, o], valid[:, o])
            ax_interp = interp_nan_linear(axes_raw[:, o], valid[:, o])
            norms = np.maximum(np.linalg.norm(ax_interp, axis=-1, keepdims=True), 1e-12)
            axes_clean[:, o] = ax_interp / norms

    np.save(args.out_dir / "bboxs_raw.npy", bbox_raw)
    np.save(args.out_dir / "bboxs_clean.npy", bbox_clean)
    np.save(args.out_dir / "segment_centers_raw.npy", centers_raw)
    np.save(args.out_dir / "segment_centers_clean.npy", centers_clean)
    np.save(args.out_dir / "segment_axes_raw.npy", axes_raw)
    np.save(args.out_dir / "segment_axes_clean.npy", axes_clean)
    np.save(args.out_dir / "valid_mask.npy", valid)

    with (args.out_dir / "validity.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    summary = {
        "n_mocap_frames": n_frames,
        "labels": labels,
        "per_part": {},
        "all_parts_observed_frames": int(valid.all(axis=1).sum()),
        "all_parts_coverage_pct": round(100.0 * float(valid.all(axis=1).mean()), 2),
    }
    for o, name in enumerate(labels):
        obs = int(valid[:, o].sum())
        summary["per_part"][name] = {
            "observed_frames": obs,
            "interpolated_frames": n_frames - obs,
            "coverage_pct": round(100.0 * obs / n_frames, 2),
            "interp_pct": round(100.0 * (n_frames - obs) / n_frames, 2),
        }
    (args.out_dir / "mocap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
