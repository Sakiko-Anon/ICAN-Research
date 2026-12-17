
"""Compare pose steps, condition channels and action timing on one absolute clock."""
import argparse
import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation

from context import BOX, CFG, GROUPS, HISTORY, LAYOUT, RUN, dump, historical, load_window
from offline import write_csv
from window_stitch import decode, geo


FPS = CFG["fps"]
SPLITS = ("REVIEWED_VALID", "OBSERVED", "RESAMPLED_BETWEEN_OBSERVED", "CLEAN_FILL_TOUCHED")
REGIONS = ("enter", "interior", "exit", "non_overlap")
METHODS = ("baseline", "overlap_blend", "conditioned_sliding")
JOINTS = ("Hips", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
          "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftFoot", "RightFoot")


def norm(a):
    return np.linalg.norm(a, axis=-1)


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def wrap_degrees(a):
    return (a + 180) % 360 - 180


def yaw(q):
    rotation = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    return np.degrees(np.arctan2(*rotation.apply([0, 0, 1])[:, [0, 2]].T))


def padded_diff(a, order):
    padded = np.full_like(a, np.nan, dtype=float)
    padded[order:] = np.diff(a, n=order, axis=0) * FPS**order
    return padded


def present(a):
    return float(a) if np.isfinite(a) else ""


def region(S):
    return LAYOUT.overlap_steps().get(S, (-1, "non_overlap"))


def kinematics(tag, method, fk, q, facing, selected):
    speed = padded_diff(fk, 1)
    acceleration = norm(padded_diff(fk, 2))
    jerk = norm(padded_diff(fk, 3))
    step = norm(speed) / FPS
    angle = np.vstack((np.full((1, q.shape[1]), np.nan), geo(q[:-1], q[1:])))
    euler_delta = np.r_[np.nan, np.abs(wrap_degrees(np.diff(yaw(q[:, 0]))))]
    facing_delta = np.r_[np.nan, geo(facing[:-1], facing[1:])] if facing is not None else np.full(len(fk), np.nan)
    rows = []
    for S in range(1, len(fk)):
        lo, section = region(S)
        row = dict(group=tag, method=method, from_S=S-1, to_S=S, overlap_start=lo,
                   region=section, historical_hard_cut=section=="exit",
                   all_joint_step_max_BU=float(step[S].max()),
                   all_joint_speed_max_BU_s=float(step[S].max() * FPS),
                   all_joint_accel_max_BU_s2=present(np.max(acceleration[S])),
                   all_joint_jerk_max_BU_s3=present(np.max(jerk[S])),
                   all_local_geodesic_max_deg=float(angle[S].max()),
                   all_local_geodesic_mean_deg=float(angle[S].mean()),
                   pelvis_heading_step_deg=present(euler_delta[S]),
                   facing_geodesic_step_deg=present(facing_delta[S]))
        for name, j in selected.items():
            row[f"{name}_step_BU"] = float(step[S, j])
            row[f"{name}_speed_BU_s"] = float(step[S, j] * FPS)
            row[f"{name}_accel_BU_s2"] = present(acceleration[S, j])
            row[f"{name}_jerk_BU_s3"] = present(jerk[S, j])
            row[f"{name}_local_geodesic_deg"] = float(angle[S, j])
        rows.append(row)
    return rows, step, angle


def external_mask(group):
    mask = np.zeros((CFG["features"], CFG["joints"], 12), dtype=bool)
    for lo in LAYOUT.starts:
        f, x, m = load_window(group, lo)
        mask[lo:lo+len(f)] |= m[0, :CFG["joints"], :, :len(f)].transpose(2, 0, 1)
    return mask


def condition_rows(tag, method, pose, raw, encoded, target, reference, proxy, splits, mean, std, mask, j):
    fk = pose["global_positions"]
    root = fk[:, 0]
    ref_root = reference["global_positions"][:, 0]
    q = pose["local_rotations"]
    facing = pose.get("facing")
    ric = pose.get("ric", pose.get("reencoded_ric"))
    scale = 1 / float(pose["scale_to_frozen"])
    el = list(pose["joint_names"]).index("mixamorig:LeftForeArm")
    rest_ratio = norm(reference["global_positions"][0, j] - reference["global_positions"][0, el]) / norm(fk[0, j] - fk[0, el])
    shifted = rest_ratio * fk[:, j] + ref_root[0] - rest_ratio * root[0]
    dx = (root - ref_root) / scale
    result = []
    for split, sel in splits.items():
        row = dict(group=tag, method=method, stratum=split, frames=int(sel.sum()),
                   aligned_FK_proxy_RMS_BU=rms(norm((shifted-proxy)[sel])/scale),
                   world_FK_proxy_RMS_BU=rms(norm((fk[:,j]-proxy)[sel])/scale),
                   root_relative_FK_proxy_RMS_BU=rms(norm(((fk[:,j]-root)-(proxy-ref_root))[sel])/scale),
                   root_xyz_RMS_BU=rms(norm(dx[sel])),
                   root_horizontal_RMS_BU=rms(norm(dx[sel][:,[0,2]])),
                   root_height_RMS_BU=rms(dx[sel,1]),
                   pelvis_orientation_RMS_deg=rms(geo(q[sel,0], reference["local_rotations"][sel,0])),
                   facing_orientation_RMS_deg=rms(geo(facing[sel], reference["facing"][sel])) if facing is not None else "",
                   root_relative_RIC_proxy_RMS_BU=rms(norm(((ric[:,j]-root)-(proxy-ref_root))[sel])/scale) if ric is not None else "",
                   world_RIC_proxy_RMS_BU=rms(norm((ric[:,j]-proxy)[sel])/scale) if ric is not None else "",
                   RIC_to_FK_wrist_RMS_BU=rms(norm((ric[:,j]-fk[:,j])[sel])/scale) if ric is not None else "",
                   raw_external_keep_max_norm="", reencoded_external_keep_max_norm="",
                   reencoded_wrist_keep_RMS_BU="", locked_wrist_RIC_proxy_RMS_BU="", locked_wrist_FK_proxy_RMS_BU="",
                   locked_wrist_frames="")
        if raw is not None:
            keep = mask & sel[:-1, None, None]
            wrist_mask = keep[:,j,:3].all(axis=1)
            row["raw_external_keep_max_norm"] = float(np.max(abs(((raw-target)/std)[keep]), initial=0))
            row["reencoded_external_keep_max_norm"] = float(np.max(abs(((encoded-target)/std)[keep]), initial=0))
            row["locked_wrist_frames"] = int(wrist_mask.sum())
            if wrist_mask.any():
                row["reencoded_wrist_keep_RMS_BU"] = rms(norm((encoded-target)[wrist_mask,j,:3])/scale)
                if ric is not None:
                    drift = (proxy-ref_root)[:-1]
                    row["locked_wrist_RIC_proxy_RMS_BU"] = rms(norm(((ric[:,j]-root)[:-1]-drift)[wrist_mask])/scale)
                    row["locked_wrist_FK_proxy_RMS_BU"] = rms(norm(((fk[:,j]-root)[:-1]-drift)[wrist_mask])/scale)
        result.append(row)
    return result


def action(fk, selected):
    arm = fk[:, selected["LeftForeArm"]] - fk[:, selected["LeftArm"]]
    elevation = np.degrees(np.arctan2(arm[:, 1], norm(arm[:, [0, 2]]))) + 90
    peak = int(np.argmax(elevation))
    root = fk[:, :1]
    upper = dict(upper_peak_deg=float(elevation[peak]), upper_peak_S=peak,
                 upper_start_deg=float(elevation[0]), upper_end_deg=float(elevation[-1]),
                 upper_peak_to_end_deg=float(elevation[peak]-elevation[-1]),
                 upper_range_deg=float(np.ptp(elevation)),
                 upper_max_in_S75_155_deg=float(np.max(elevation[75:156])),
                 upper_max_in_S255_305_deg=float(np.max(elevation[255:306])),
                 final_vs_start_all_joints_rms_BU=rms(norm((fk-root)[-1]-(fk-root)[0])))
    for name in ("LeftHand","RightHand","LeftFoot","RightFoot"):
        relative = (fk-root)[:,selected[name]]
        upper[f"{name}_relative_excursion_BU"] = float(norm(relative-relative[0]).max())
        upper[f"{name}_relative_end_start_BU"] = float(norm(relative[-1]-relative[0]))
    return upper, elevation


def forward_rows(tag, method, pose, raw, encoded, selected):
    fk = pose["global_positions"]
    scale = 1 / float(pose["scale_to_frozen"])
    facing = Rotation.from_quat(pose["facing"][1:, [1, 2, 3, 0]]).inv()
    actual = np.diff(fk, axis=0)
    rows = []
    for S in (*LAYOUT.overlap_steps(), len(fk)-1):
        index = S - 1
        raw_world = facing[index].apply(raw[index,:,9:12])
        encoded_world = facing[index].apply(encoded[index,:,9:12])
        lo, section = region(S)
        row = dict(group=tag, method=method, from_S=index, to_S=S, overlap_start=lo, region=section,
                   root_XZ_raw_residual_BU_step=float(norm((raw_world[0]-actual[index,0])[[0,2]])/scale),
                   all_joint_raw_velocity_rms_residual_BU_step=rms(norm(raw_world-actual[index])/scale),
                   all_joint_reencoded_velocity_rms_residual_BU_step=rms(norm(encoded_world-actual[index])/scale))
        for name, j in selected.items():
            row[f"{name}_raw_err_BU_step"] = float(norm(raw_world[j]-actual[index,j])/scale)
            row[f"{name}_reencoded_err_BU_step"] = float(norm(encoded_world[j]-actual[index,j])/scale)
            row[f"{name}_actual_speed_BU_s"] = float(norm(actual[index,j])/scale*FPS)
        rows.append(row)
    return rows


def load(path):
    with np.load(path) as z:
        return dict(z)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offline-only", action="store_true")
    args = p.parse_args()
    stages = METHODS[:2] if args.offline_only else METHODS
    prefix = "offline_" if args.offline_only else ""
    target, mean, std, rig, valid, scale = historical.inputs()
    names = rig["joint_names"]
    selected = {n: names.index("mixamorig:"+n) for n in JOINTS}
    j = selected["LeftHand"]
    traj = RUN / "comparison/trajectories"
    baseline_rows, conditions, seams, forwards, region_rows = [], [], [], [], []
    reference = load(BOX / "fixed_ik/motion.npz")
    reference["facing"] = decode(target, rig["parents"], rig["tpos_offsets"]).facing
    proxy = load(BOX / "comparison_proxy.npz")["wrist_proxy"]
    with (HISTORY / "inputs/frame_mapping.csv").open() as f:
        source = list(csv.DictReader(f))
    assert [int(x["S"]) for x in source] == list(range(CFG["poses"]))
    splits = {s: (valid if s == "REVIEWED_VALID" else np.array([x["bbox_time_status_left_arm"] == s for x in source]))
              for s in SPLITS}
    with (HISTORY / "comparison/keyframes/source_labels.csv").open(encoding="utf-8-sig") as f:
        labels = [row for row in csv.DictReader(f) if row["shoulder_x_px"] and row["elbow_x_px"]]
    lateral = rig["tpos_first_frame"][selected["LeftArm"]] - rig["tpos_first_frame"][selected["RightArm"]]
    lateral[1] = 0
    lateral /= norm(lateral)
    source_frames = np.array([int(row["S"]) for row in labels])
    source_direction = np.array([[float(row["elbow_x_px"])-float(row["shoulder_x_px"]),
                                  float(row["shoulder_y_px"])-float(row["elbow_y_px"])] for row in labels])
    source_direction /= norm(source_direction)[:, None]
    records = [(method, group, RUN / method / group) for group in GROUPS for method in stages]
    records += [(name, "reference", BOX / name) for name in ("fixed_ik", "linear_fixed_ik")]
    affected = np.array(sorted(LAYOUT.overlap_steps()))
    cuts = np.array(LAYOUT.starts[1:]) + LAYOUT.overlap
    hard_stats = {}
    for method, group, folder in records:
        pose = load(folder / "motion.npz")
        fk = pose["global_positions"] / scale
        q = pose["local_rotations"]
        facing = pose.get("facing")
        assert fk.shape == (CFG["poses"], CFG["joints"], 3) and np.isfinite(fk).all() and np.isfinite(q).all()
        assert np.array_equal(pose["parents"], rig["parents"]) and np.array_equal(pose["joint_names"], names)
        assert int(pose["fps"]) == FPS and np.array_equal(pose["source_indices"], np.arange(len(fk)))
        raw = pose.get("model_features", pose.get("original_model_features"))
        encoded = pose.get("fk_reencoded_features")
        cond = condition_rows(group, method, pose, raw, encoded, target, reference, proxy, splits,
                              mean, std, external_mask(group) if group != "reference" else None, j)
        conditions.extend(cond)
        if raw is not None:
            forwards.extend(forward_rows(group, method, pose, raw, encoded, selected))
        rows, step, angle = kinematics(group, method, fk, q, facing, selected)
        seams.extend(rows)
        detail, elevation = action(fk, selected)
        upper = fk[source_frames,selected["LeftForeArm"]] - fk[source_frames,selected["LeftArm"]]
        projected = np.column_stack((upper @ lateral, upper[:,1]))
        cosine = (projected*source_direction).sum(axis=1)/np.maximum(norm(projected),1e-12)
        detail["source_visible_upper_2d_n"] = len(labels)
        detail["source_visible_upper_2d_MAE_deg"] = float(np.degrees(np.arccos(np.clip(cosine,-1,1))).mean())
        p95 = np.nanpercentile(np.delete(step[1:], cuts-1, axis=0), 95, axis=0)
        max_i = int(affected[np.argmax(step[affected, j])])
        match = dict(zip(SPLITS, (x["aligned_FK_proxy_RMS_BU"] for x in cond)))
        if method == "baseline":
            archive = json.loads((folder / "status.json").read_text())
            hard_stats[group] = dict(p95=p95, max=archive["historical_wrist_seam_max_BU"],
                                     archive_p95=archive["historical_non_seam_p95_BU"], proxy=match)
        hard = hard_stats.get(group)
        # Archived P95 and hard-cut maximum are the frozen denominators.
        new = method in METHODS[1:]
        peak = float(step[max_i,j])
        reduction = 1 - peak/hard["max"] if new else ""
        ratio = peak/hard["archive_p95"] if new else ""
        length = norm(fk[:,1:]-fk[:,rig["parents"][1:]])
        bone = float(np.max(abs(length-norm(rig["tpos_offsets"][1:])/scale)))
        export_path = (BOX / group if method == "baseline" else folder) / "export_verification.json"
        exp = json.loads(export_path.read_text()) if export_path.exists() else {}
        gate = CFG["acceptance"]
        check_continuity = new and reduction >= gate["wrist_reduction_min"] and ratio <= gate["wrist_hard_non_seam_p95_multiplier"]
        ratios = {s: match[s]/hard["proxy"][s]-1 for s in SPLITS} if new else {}
        proxy_pass = new and all(ratios[s] <= gate["wrist_proxy_valid_rms_increase_max"] for s in SPLITS[:3])
        for area in REGIONS:
            ids = [s for s in range(1,len(fk)) if region(s)[1] == area]
            r = dict(group=group, method=method, region=area, steps=len(ids),
                     wrist_max_BU=float(step[ids,j].max()), wrist_p95_BU=float(np.percentile(step[ids,j],95)),
                     local_geodesic_max_deg=float(angle[ids].max()),
                     joint_step_max_BU=float(step[ids].max()))
            for joint, ix in selected.items():
                r[f"{joint}_max_BU"] = float(step[ids,ix].max())
                r[f"{joint}_max_over_hard_p95"] = float(step[ids,ix].max()/max(hard["p95"][ix],1e-12)) if hard else ""
            region_rows.append(r)
        row = dict(group=group, method=method, max_transition_wrist_BU=peak, max_transition_S=max_i,
                   max_historical_seven_wrist_BU=float(step[cuts,j].max()),
                   non_hard_cut_wrist_p95_BU=float(p95[j]),
                   true_non_overlap_wrist_p95_BU=float(np.percentile(step[[s for s in range(1,len(fk)) if s not in affected],j],95)),
                   reduction_vs_hard=reduction, ratio_to_hard_non_cut_p95=ratio,
                   continuity="PASS" if check_continuity else ("FAIL" if new else "REFERENCE"),
                   proxy_retention="PASS" if proxy_pass else ("FAIL" if new else "REFERENCE"),
                   reviewed_valid_proxy_RMS_BU=match[SPLITS[0]], observed_proxy_RMS_BU=match[SPLITS[1]],
                   resampled_proxy_RMS_BU=match[SPLITS[2]], fill_proxy_RMS_BU=match[SPLITS[3]],
                   reviewed_valid_proxy_relative_change=ratios.get(SPLITS[0],""),
                   observed_proxy_relative_change=ratios.get(SPLITS[1],""),
                   resampled_proxy_relative_change=ratios.get(SPLITS[2],""),
                   bone_length_max_error_BU=bone,
                   glb_max_error_BU=exp.get("direct_errors",exp.get("errors",{})).get("glb",""),
                   fbx_max_error_BU=exp.get("direct_errors",exp.get("errors",{})).get("fbx",""),
                   execution="PASS" if bone < gate["fixed_bone_length_BU_lt"] and exp.get("pass_roundtrip") else "PARTIAL",
                   **detail)
        baseline_rows.append(row)
        np.savez_compressed(traj / f"{prefix}{group}_{method}.npz", S=np.arange(len(fk)),
                            joint_names=names, fk_BU=fk, wrist_proxy_BU=proxy/scale,
                            left_wrist_speed_BU_s=step[:,j]*FPS, local_geodesic_deg=angle,
                            upper_elevation_deg=elevation)
        print(group, method, peak, max_i, row["continuity"], match[SPLITS[0]], row["proxy_retention"], flush=True)
    write_csv(RUN / f"comparison/{prefix}metrics.csv", baseline_rows)
    write_csv(RUN / f"audit/{prefix}seam_metrics.csv", seams)
    write_csv(RUN / f"audit/{prefix}condition_residuals.csv", conditions)
    write_csv(RUN / f"audit/{prefix}region_summary.csv", region_rows)
    write_csv(RUN / f"audit/{prefix}forward_velocity.csv", forwards)
    dump(RUN / f"comparison/{prefix}metrics.json", baseline_rows)


if __name__ == "__main__":
    main()


