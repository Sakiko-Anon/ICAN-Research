"""Trace the frozen coordinates, source evidence, proxy construction and fixed IK."""
import argparse
import subprocess

import numpy as np
from scipy.linalg import rq

from common import (ADAPTER, ARM, BOX, KEYS, MOCAP, MOGEN, OLD, ROOT, RUN, S, SOURCE, VIDEO,
                    angle, csv_read, fk, idx, nload, norm, qmatrix, read_json, save_csv, save_json,
                    sha, unit)


def resample(values):
    return (values[S // 2] + values[(S + 1) // 2]) / 2


def affine(matrix, translation):
    value = np.eye(4)
    value[:3, :3] = matrix
    value[:3, 3] = translation
    return value


def project(projection, points):
    h = np.asarray(points) @ projection[:, :3].T + projection[:, 3]
    return h[..., :2] / h[..., 2:3]


def fit_projection(points, pixels):
    """Fit a projective camera to one saved Pi3 point map, in normalized coordinates."""
    center = points.mean(axis=0)
    scale = np.sqrt(3) / np.mean(norm(points - center))
    pos = np.column_stack(((points - center) * scale, np.ones(len(points))))
    center_px = np.array([251.5, 251.5])
    scale_px = 1 / 252
    u, v = ((pixels - center_px) * scale_px).T
    zero = np.zeros_like(pos)
    equations = np.vstack((np.column_stack((pos, zero, -u[:, None] * pos)),
                           np.column_stack((zero, pos, -v[:, None] * pos))))
    _, _, vt = np.linalg.svd(equations, full_matrices=False)
    denorm = np.array([[1 / scale_px, 0, center_px[0]], [0, 1 / scale_px, center_px[1]], [0, 0, 1]])
    camera = denorm @ vt[-1].reshape(3, 4) @ affine(np.eye(3) * scale, -center * scale)
    camera /= norm(camera[2, :3])
    if np.median(points @ camera[2, :3] + camera[2, 3]) < 0:
        camera *= -1
    return camera


def camera_audit(sample, world_to_bbox):
    p = MOCAP / f"inputs/working_pi3/point_maps/{sample:05d}.npy"
    xyz = np.load(p, allow_pickle=True).item()["world_points"][0, 0]
    grid = np.arange(10, 504, 22)
    u, v = np.meshgrid(grid, grid)
    points, pixels = xyz[v.ravel(), u.ravel()], np.column_stack((u.ravel(), v.ravel()))
    finite = np.isfinite(points).all(axis=1)
    points, pixels = points[finite], pixels[finite]
    train = np.arange(len(points)) % 3 != 0
    camera = fit_projection(points[train], pixels[train])
    residual = norm(project(camera, points[~train]) - pixels[~train])
    intrinsic, axes = rq(camera[:, :3])
    signs = np.diag(np.where(np.diag(intrinsic) < 0, -1., 1.))
    intrinsic, axes = intrinsic @ signs, signs @ axes
    if np.linalg.det(axes) < 0:
        intrinsic, axes = -intrinsic, -axes
    translation = np.linalg.solve(intrinsic, camera[:, 3])
    image = np.array([[1080/504, 0, (1080/504-1)/2], [0, 1920/504, (1920/504-1)/2], [0, 0, 1]])
    P = image @ camera @ np.linalg.inv(world_to_bbox)
    return P, {"M": int(sample), "S": int(sample * 2), "heldout_grid_points": int((~train).sum()),
               "pointmap_heldout_p95_model_px": float(np.percentile(residual, 95)),
               "pointmap_heldout_max_model_px": float(residual.max()),
               "world_to_camera_fit": affine(axes, translation).tolist(),
               "camera_to_world_fit": np.linalg.inv(affine(axes, translation)).tolist(),
               "intrinsic_504_fit": (intrinsic / intrinsic[2, 2]).tolist(),
               "bbox_basis_to_source_pixels": P.tolist()}


def mirror_check():
    def frames(path):
        return np.frombuffer(subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-vf",
            "select='eq(n,0)+eq(n,105)+eq(n,370)',scale=180:320", "-fps_mode", "passthrough",
            "-pixel_format", "rgb24", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
        ]), np.uint8).reshape(3, 320, 180, 3).astype(float)
    a, b = frames(SOURCE / "VID_20261203_183137.mp4"), frames(VIDEO)
    return {"frames": [0, 105, 370], "direct_rgb_mae": np.mean(abs(a-b), axis=(1, 2, 3)).tolist(),
            "mirrored_rgb_mae": np.mean(abs(a[:, :, ::-1]-b), axis=(1, 2, 3)).tolist()}


def main(smoke):
    source = read_json(MOGEN / "inputs/source_manifest.json")
    for name in ("bboxs_raw.npy", "bboxs_clean.npy", "bbox_validity.csv"):
        assert sha(MOGEN / "inputs" / name) == sha(MOCAP / "bbox" / name)
    assert sha(VIDEO) == read_json(RUN / "config/protocol.json")["source_sha256"]
    raw, clean = (np.load(MOCAP / "bbox" / f"bboxs_{tag}.npy") for tag in ("raw", "clean"))
    assert raw.shape == clean.shape == (186, 2, 8, 3) and np.isfinite(clean).all()
    visibility = csv_read(MOCAP / "bbox/bbox_validity.csv")
    assert len(visibility) == 372
    for i, row in enumerate(visibility):
        m, j = divmod(i, 2)
        assert (m, 2*m, j) == tuple(int(row[key]) for key in ("M", "S", "obj"))
        assert np.isfinite(raw[m, j]).all() == (row["status"] == "OBSERVED")
    timeline = csv_read(MOGEN / "inputs/frame_mapping.csv")
    assert len(timeline) == 371
    for s, row in enumerate(timeline):
        assert (s, s//2, (s+1)//2) == tuple(int(row[key]) for key in ("S", "left_M", "right_M"))
        assert float(row["alpha_M"]) == (s % 2) / 2 and abs(float(row["time_s"]) - s/30) < 1e-9
    body = ADAPTER / "delivery_reviewed"
    b = nload(body / "xbot_ik_condition.npz")
    meta = read_json(body / "verification.json")
    canonical = nload(ADAPTER / "native_delivery_reviewed/xbot_motion_features.npz")
    assert np.array_equal(b["joint_names"], canonical["joint_names"])
    rig = np.load(BOX / "rig52/cond.npy", allow_pickle=True).item()["XBot52"]
    order = [b["joint_names"].tolist().index(n) for n in rig["joint_names"]]
    sh, el, wr = [idx(b["joint_names"], name) for name in ARM]
    off, parents = b["tpos_offsets"], b["parents"]
    rest = b["tpos_first_frame"]
    clean30 = resample(clean)
    centers = clean30.mean(axis=2)
    ground = np.array(read_json(MOCAP / "inputs/provenance/legacy_ground_alignment.json")["world_to_yup"])
    basis = nload(OLD / "intermediate/m1/T_world_to_target.npz")["R"]
    historical_t = nload(OLD / "intermediate/m1/T_world_to_target.npz")["t"]
    length = norm(off[[el, wr]])
    first = meta["anchor_source_frame"]
    c0, c1 = centers[first]
    scale = meta["scale"]
    displacement_matrix = scale * basis
    root_d = (centers[:, 0] - c0) @ displacement_matrix.T
    anchor = rest[sh] + .95 * (rest[wr] - rest[sh])
    proxy = anchor + ((centers[:, 1] - centers[:, 0]) - (c1-c0)) @ displacement_matrix.T + root_d
    np.testing.assert_allclose(proxy, b["wrist_proxy"], atol=1e-12)
    fixed, _ = fk(qmatrix(b["local_rotations"]), b["root_translation"], parents, off)
    np.testing.assert_allclose(fixed, b["global_positions"], atol=1e-12)

    a = fixed[0]
    c = canonical["canonical_global_positions"][0]
    u, _, vt = np.linalg.svd((a-a.mean(axis=0)).T @ (c-c.mean(axis=0)))
    canonical_rot = (u @ vt).T
    canonical_t = c.mean(axis=0) - canonical_rot @ a.mean(axis=0)
    np.testing.assert_allclose(fixed @ canonical_rot.T + canonical_t, canonical["canonical_global_positions"], atol=1e-7)
    historical = nload(BOX / "fixed_ik/motion.npz")
    np.testing.assert_allclose(canonical["canonical_global_positions"][:, order],
                               historical["global_positions"] * historical["scale_to_frozen"], atol=1e-7)

    # Derived registration for image diagnostics: align the frozen rest torso midpoint
    # to the first torso box center. No visible shoulder, elbow or wrist labels fit it.
    torso_midpoint = (rest[idx(b["joint_names"], "Spine2")] + rest[idx(b["joint_names"], "Hips")]) / 2
    bbox_to_rig_display = affine(displacement_matrix, torso_midpoint - displacement_matrix @ c0)
    world_to_bbox = affine(ground, np.zeros(3))
    model_scale = float(1 / historical["scale_to_frozen"])
    label_rows = csv_read(KEYS)
    keys = {int(r["S"]): r for r in label_rows}
    samples = [0, 52, 53, 184, 185] if smoke else range(186)
    camera_fits = [camera_audit(m, world_to_bbox) for m in samples]
    projections = dict(zip(samples, (fit[0] for fit in camera_fits)))
    mirrors = mirror_check()
    assert max(mirrors["direct_rgb_mae"]) < min(mirrors["mirrored_rgb_mae"])
    print("determinants", np.linalg.det(ground), np.linalg.det(basis), np.linalg.det(canonical_rot),
          "camera p95 max", max(c[1]["pointmap_heldout_p95_model_px"] for c in camera_fits))
    print("mirror check", mirrors)

    dist = norm(proxy-fixed[:, sh])
    excess = np.maximum.reduce([dist-length.sum(), abs(length[0]-length[1])-dist, np.zeros_like(dist)])
    bl_error = norm(fixed[:, 1:] - fixed[:, parents[1:]]) - norm(off[1:])
    reach = norm(fixed[:, wr]-proxy)
    assert np.array_equal(excess > 1e-6, b["ik_clamped"].astype(bool))
    assert np.max(abs(bl_error)) < 1e-6
    events = sorted(set(keys) | {369})
    endpoints = []
    arm_relative = (centers[:, 1] - centers[:, 0]) @ basis.T
    for s in [0, 105, 369, 370]:
        item = {"S": s, "has_feature": s < 370, "M_left": int(s//2), "M_right": int((s+1)//2),
                "left_arm_status": timeline[s]["bbox_time_status_left_arm"], "relative_bbox_target_axes": arm_relative[s].tolist(),
                "raw_bbox_centers": [v.tolist() if np.isfinite(v).all() else None for v in resample(raw)[s].mean(axis=1)],
                "clean_bbox_centers": centers[s].tolist(), "shoulder": fixed[s, sh].tolist(),
                "wrist_proxy": proxy[s].tolist(), "elbow_fk": fixed[s, el].tolist(), "wrist_fk": fixed[s, wr].tolist(),
                "source_upper_arm_elevation_deg": None, "ik_upper_arm_elevation_deg": float(angle(fixed[s, el]-fixed[s, sh], [0,-1,0])),
                "ik_shoulder_wrist_elevation_deg": float(angle(fixed[s, wr]-fixed[s, sh], [0,-1,0]))}
        if s in keys and keys[s]["elbow_x_px"]:
            row = keys[s]
            vec = [float(row["elbow_x_px"])-float(row["shoulder_x_px"]), float(row["elbow_y_px"])-float(row["shoulder_y_px"])]
            item["source_upper_arm_elevation_deg"] = float(angle(vec, [0,1]))
        endpoints.append(item)
    if smoke:
        save_json("logs/source_smoke.json", {"endpoints": endpoints, "cameras": [c[1] for c in camera_fits], "mirror": mirrors})
        return

    obs_counts = {}
    observations = []
    for obj in (0, 1):
        rows = visibility[obj::2]
        delta_raw = np.r_[np.nan, norm(np.diff(raw[:, obj].mean(axis=1), axis=0))]
        delta_clean = np.r_[np.nan, norm(np.diff(clean[:, obj].mean(axis=1), axis=0))]
        finite = delta_raw[np.isfinite(delta_raw)]
        threshold = np.median(finite) + 6 * 1.4826 * np.median(abs(finite - np.median(finite)))
        obs_counts[str(obj)] = {"status_counts": {k: sum(r["status"] == k for r in rows) for k in sorted({r["status"] for r in rows})},
                                "clean_source_counts": {k: sum(r["clean_source"] == k for r in rows) for k in sorted({r["clean_source"] for r in rows})},
                                "raw_adjacent_evaluable": len(finite), "raw_center_jump_threshold_Pi3": float(threshold),
                                "raw_center_jump_count": int((delta_raw > threshold).sum()),
                                "max_clean_center_step_Pi3": float(np.nanmax(delta_clean))}
        for m, row in enumerate(rows):
            observations.append({"M": m, "S": m*2, "object": obj, "status": row["status"], "reason": row["reason"],
                                 "clean_source": row["clean_source"], "clean_left_M": row["source_left_M"],
                                 "clean_right_M": row["source_right_M"], "raw_center_step_Pi3": delta_raw[m],
                                 "clean_center_step_Pi3": delta_clean[m], "raw_jump_eligible": bool(np.isfinite(delta_raw[m])),
                                 "raw_center_jump": bool(delta_raw[m] > threshold), "jump_threshold_Pi3": threshold,
                                 "candidate_center_step_Pi3": row["candidate_center_step"],
                                 "candidate_rotation_change_deg": row["candidate_rotation_change_deg"]})
    valid = historical["valid_wrist"]
    save_csv("input_quality/observation_statistics.csv", observations)
    save_csv("input_quality/reachability.csv", [
        {"S": int(s), "time_s": s/30, "left_M": s//2, "right_M": (s+1)//2,
         "resampled": bool(s % 2), "arm_source_status": timeline[s]["bbox_time_status_left_arm"],
         "valid_arm_support": bool(valid[s]), "generation_feature": bool(s < 370),
         "proxy_speed_BU_s": norm(proxy[s]-proxy[s-1])*30 if s else "",
         "shoulder_proxy_BU": dist[s], "min_BU": abs(length[0]-length[1]), "max_BU": length.sum(),
         "excess_BU": excess[s], "clamped": bool(b["ik_clamped"][s]), "ik_residual_BU": reach[s],
         "max_bone_error_BU": max(abs(bl_error[s]))} for s in S])
    torso_height = np.ptp(project(projections[0], clean[0, 0])[:, 1])
    source_comparisons = []
    figure_points = {}
    rig_to_bbox = np.linalg.inv(bbox_to_rig_display)
    for s in events:
        P = (projections[s//2] + projections[(s+1)//2]) / 2
        predicted_bbox = project(P, centers[s, 1])
        predicted_ik = project(P @ rig_to_bbox, fixed[s, [sh, el, wr]])
        predicted_target = project(P @ rig_to_bbox, proxy[s])
        edges = clean30[s, 1, [1, 2, 4]] - clean30[s, 1, 0]
        axes = unit(edges[norm(edges).argmax()])
        axis_img = project(P, centers[s, 1] + np.array([-1, 1])[:, None]*axes*.08)
        box_to_upper = min(angle(axes@basis.T, fixed[s, el]-fixed[s, sh]), angle(-axes@basis.T, fixed[s, el]-fixed[s, sh]))
        root_evidence = {"source_pixels": [], "projected_ik": predicted_ik.tolist(), "projected_target": predicted_target.tolist(),
                         "projected_bbox_center": predicted_bbox.tolist(), "projected_box_axis": axis_img.tolist(),
                         "bbox_corners": project(P, clean30[s, 1]).tolist()}
        for i, joint in enumerate(("shoulder", "elbow", "wrist")):
            row = keys.get(s, {})
            x, y = row.get(joint+"_x_px"), row.get(joint+"_y_px")
            label = np.array([float(x), float(y)]) if x and y else None
            chosen = predicted_ik[i]
            e = float(norm(chosen-label)) if label is not None else None
            ec = float(norm(predicted_bbox-label)) if label is not None and joint == "wrist" else None
            et = float(norm(predicted_target-label)) if label is not None and joint == "wrist" else None
            root_evidence["source_pixels"].append(None if label is None else label.tolist())
            source_comparisons.append({"S": s, "joint": joint, "label_status": row.get(joint+"_status", "NO_LABEL"),
                                       "label_x_px": x or "", "label_y_px": y or "", "projected_ik_x_px": chosen[0],
                                       "projected_ik_y_px": chosen[1], "registered_ik_error_px": e,
                                       "registered_ik_error_per_torso_height": None if e is None else e/torso_height,
                                       "bbox_center_to_visible_wrist_px": ec, "bbox_center_to_wrist_per_torso_height": None if ec is None else ec/torso_height,
                                       "registered_target_to_visible_wrist_px": et,
                                       "registered_target_to_wrist_per_torso_height": None if et is None else et/torso_height,
                                       "bbox_major_axis_vs_ik_upper_unoriented_deg": box_to_upper,
                                       "S0_projected_torso_bbox_height_px": torso_height})
        figure_points[str(s)] = root_evidence
    save_csv("input_quality/proxy_error.csv", source_comparisons)
    save_json("intermediate/source_figure_points.json", figure_points)
    BFS = list(rig["joint_names"])
    save_csv("source_audit/joint_mapping.csv", [
        {"model_bfs": j, "joint_name": name, "adapter_index": order[j], "model_bfs_parent": rig["parents"][j],
         "parent_name": BFS[rig["parents"][j]] if j else "", "effective": True,
         "source_role": {"mixamorig:LeftHand": "BBox 1 center-displacement proxy", "mixamorig:LeftForeArm": "two-bone IK inferred elbow",
                         "mixamorig:LeftArm": "torso-relative frozen rig shoulder", "mixamorig:Hips": "torso center displacement"}.get(name, "")}
        for j, name in enumerate(BFS)])
    save_json("source_audit/transform_matrices.json", {
        "convention": "column vectors; no independent calibration; camera matrices fit frozen Pi3 world_points back to the pixel grid",
        "processed_image_to_pointmap_center_pixels": [[504/1080,0,(504/1080-1)/2],[0,504/1920,(504/1920-1)/2],[0,0,1]],
        "original_sensor_to_processed_center_pixels": [[0,-1,1079],[1,0,0],[0,0,1]],
        "Pi3_world_to_bbox_Y_up": world_to_bbox.tolist(), "bbox_Y_up_to_historical_target": affine(basis, historical_t).tolist(),
        "bbox_delta_to_adapter_BU": displacement_matrix.tolist(),
        "bbox_torso_centroid_to_adapter_root_BU": affine(displacement_matrix, rest[0] - displacement_matrix@c0).tolist(),
        "bbox_arm_centroid_to_adapter_wrist_proxy_BU": affine(displacement_matrix, anchor - displacement_matrix@c1).tolist(),
        "note": "Historical target translation is unused by current adapter. Both live affines are relative to S0. Root local translation is subtracted from positions for root-relative analysis.",
        "adapter_world_to_native_canonical": affine(canonical_rot, canonical_t).tolist(),
        "native_canonical_to_model": affine(model_scale*np.eye(3), np.zeros(3)).tolist(),
        "bbox_to_adapter_display_registration_only": bbox_to_rig_display.tolist(),
        "adapter_world_to_xbot_root_by_S": [affine(np.eye(3), -root).tolist() for root in b["root_translation"]],
        "determinants": {"ground": float(np.linalg.det(ground)), "adapter": float(np.linalg.det(basis)),
                         "canonical": float(np.linalg.det(canonical_rot))},
        "camera_fits": [c[1] for c in camera_fits], "mirror_check": mirrors,
        "verification_keyframes": endpoints})
    save_json("input_quality/summary.json", {"observations": obs_counts, "poses_supported": int(valid.sum()),
              "even_supported": int(valid[::2].sum()), "odd_supported": int(valid[1::2].sum()),
              "poses_clamped": int(b["ik_clamped"].sum()), "max_ik_error_BU": float(reach.max()),
              "max_bone_error_BU": float(abs(bl_error).max()), "lengths_BU": length.tolist(),
              "source_manifest_entries": list(source) })
    print("source audit", obs_counts, "reachable", len(S) - int(b["ik_clamped"].sum()), "valid", int(valid.sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args().smoke)
