"""Reconstruct historical UniMate inpainting and decompose wrist decoding without sampling."""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from common import (ARM, BOX, GROUPS, KEYS, LEGS, RUN, S, SEAMS, STARTS, STITCH, TORSO,
                    angle, csv_read, fk, history_paths, idx, nload, norm, qmatrix, rms,
                    read_json, save_csv, save_json, unit, xyz_row)


def rotations_6d(values):
    x, y = np.moveaxis(values.reshape(*values.shape[:-1], 2, 3), -2, 0)
    a = unit(x)
    c = np.cross(a, unit(y))
    ok = (norm(x) > 1e-6) & (norm(y) > 1e-6) & (norm(c) > 1e-6)
    c = unit(c)
    b = np.cross(c, a)
    return np.where(ok[..., None, None], np.stack((a, b, c), axis=-1), np.eye(3))


def motion_from_features(features, parents, offsets):
    f = np.concatenate((features, features[-1:]))
    hml = rotations_6d(f[:, :, 3:9])
    facing_inv = hml[:, 0].transpose(0, 2, 1)
    vel = np.zeros((len(f), 3))
    vel[1:, [0, 2]] = f[:-1, 0][:, [9, 11]]
    root = np.cumsum((facing_inv @ vel[..., None])[..., 0], axis=0)
    root[:, 1] = f[:, 0, 1]
    ric = (facing_inv[:, None] @ f[:, 1:, :3, None])[..., 0]
    ric[:, :, [0, 2]] += root[:, None, [0, 2]]
    ric = np.concatenate((root[:, None], ric), axis=1)
    pooled = np.zeros_like(hml)
    for j, p in enumerate(parents[1:], 1):
        pooled[:, p] += hml[:, j]
    nonleaves = np.unique(parents[1:])
    u, _, vt = np.linalg.svd(pooled[:, nonleaves])
    u[..., :, -1] *= np.sign(np.linalg.det(u@vt))[..., None]
    local = np.broadcast_to(np.eye(3), hml.shape).copy()
    local[:, nonleaves] = u @ vt
    positions, world_rot = fk(local, root, parents, offsets)
    return positions, ric, local, world_rot, hml


def rotation_angle(matrix):
    return np.degrees(np.arccos(np.clip((np.trace(matrix, axis1=-1, axis2=-2)-1)/2, -1, 1)))


def heading(matrix):
    front = matrix[..., :, 2]
    return np.degrees(np.arctan2(front[..., 0], front[..., 2]))


def quat_row(label, matrix):
    quat = Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]]
    return {f"{label}_q{axis}": float(val) for axis, val in zip("wxyz", quat)}


def condition_metrics(tag, branch, names, mean, std, valid, smoke=False):
    wrist = idx(names, "LeftHand")
    windows, masks, rows = [], [], []
    count_limit = 1 if smoke else len(STARTS)
    for lo in STARTS[:count_limit]:
        path = (BOX if branch == "hard" or lo == 0 else STITCH / "conditioned_sliding") / tag / f"window_{lo:03}.npz"
        raw = nload(path)
        num = min(60, 370-lo)
        features = raw["features"][:num]
        if "mask" in raw:
            known, total = raw["known"], raw["mask"]
            external = total.copy()
            external[..., num:] = False
            history = np.zeros_like(total)
            padding = total & ~external
            sampled = None
        else:
            known, total = raw["combined_values"], raw["keep_mask"]
            external, history, padding = (raw[k] for k in ("external_mask", "history_mask", "padding_mask"))
            sampled = raw["sampled_normalized"]
        assert known.shape == total.shape == (1, 71, 12, 60)
        assert not total[:, 52:].any() and np.max(abs(known[:, 52:])) == 0
        normalized = (features-mean)/std
        error = normalized - known[0, :52, :, :num].transpose(2, 0, 1)
        selected = total[0, :52, :, :num].transpose(2, 0, 1)
        root_pattern = np.flatnonzero(external[0, 0, :, 0]).tolist()
        assert root_pattern == [1, 3, 4, 5, 6, 7, 8]
        assert np.all(external[0, wrist, :3, :num] == external[0, wrist, 0, :num][None])
        assert not external[0, 1:, 3:, :num].any()
        chosen = external[0, wrist, 0, :num]
        assert np.all(valid[lo:lo+num][chosen])
        residual = float(np.max(abs(error[selected])))
        assert residual < 1e-5, residual
        rows.append({"method": tag, "branch": branch, "start_S": lo, "real_feature_rows": num,
                     "external_root_channels": root_pattern, "external_left_wrist_count": int(chosen.sum()),
                     "external_left_wrist_channels": [0, 1, 2], "externally_kept_elements": int(external.sum()),
                     "overlap_history_elements": int(history.sum()), "time_padding_elements": int(padding.sum()),
                     "keep_active_window_max_norm_residual": residual,
                     "keep_sampler_full_max_norm_residual": float(np.max(abs(sampled[total] - known[total]))) if sampled is not None else None,
                     "conditional_slots_finite": bool(np.isfinite(known).all()), "padding_joint_keep_count": int(total[:, 52:].sum())})
        windows.append(features)
        masks.append(chosen)
    return windows, masks, rows


def longest_episode(signal, threshold):
    active = np.flatnonzero(abs(signal - signal[0]) >= threshold)
    if not len(active):
        return None, None
    batches = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    episode = max(batches, key=len)
    return int(episode[0]), int(episode[-1])


def quality_row(tag, positions, ref, proxy, valid, parents, offsets, i):
    shoulder, elbow, wrist = i
    upper = positions[:, elbow]-positions[:, shoulder]
    fore = positions[:, wrist]-positions[:, elbow]
    refupper = ref[:, elbow]-ref[:, shoulder]
    reffore = ref[:, wrist]-ref[:, elbow]
    left = positions[:, wrist] - positions[:, shoulder]
    left_rel_rms_proxy = rms(norm((positions[:, wrist]-positions[:, 0] - (proxy-ref[:, 0]))[valid]))
    lengths = norm(positions[:, 1:]-positions[:, parents[1:]])
    steps = np.diff(positions[:, wrist], axis=0)
    nonseam = ~np.isin(S[1:], SEAMS)
    accel = np.diff(steps, axis=0)
    jerk = np.diff(accel, axis=0)
    wrist_elevation = angle(left, [0,-1,0])
    return {"method": tag, "frames": len(positions), "source_supported_frames": int(valid.sum()),
            "shoulder_rms_vs_ik_world_BU": rms(norm((positions[:, shoulder]-ref[:, shoulder])[valid])),
            "elbow_rms_vs_ik_world_BU": rms(norm((positions[:, elbow]-ref[:, elbow])[valid])),
            "wrist_world_proxy_rms_BU": rms(norm((positions[:, wrist]-proxy)[valid])),
            "wrist_root_relative_proxy_rms_BU": left_rel_rms_proxy,
            "upper_direction_mean_vs_ik_deg": float(np.mean(angle(upper, refupper)[valid])),
            "fore_direction_mean_vs_ik_deg": float(np.mean(angle(fore, reffore)[valid])),
            "elbow_flexion_abs_mean_vs_ik_deg": float(np.mean(abs(angle(upper, fore)-angle(refupper, reffore))[valid])),
            "shoulder_wrist_elevation_S0_deg": wrist_elevation[0], "shoulder_wrist_elevation_S369_deg": wrist_elevation[369],
            "shoulder_wrist_elevation_S370_deg": wrist_elevation[370],
            "wrist_endpoint_displacement_root_relative_BU": norm((positions[-1, wrist]-positions[-1, 0])-(positions[0,wrist]-positions[0,0])),
            "max_bone_error_BU": float(np.max(abs(lengths-norm(offsets[1:])))),
            "wrist_max_step_BU": float(norm(steps).max()), "wrist_nonseam_p95_step_BU": float(np.percentile(norm(steps)[nonseam], 95)),
            "wrist_max_accel_BU_s2": float(norm(accel).max() * 30**2), "wrist_max_jerk_BU_s3": float(norm(jerk).max() * 30**3),
            "wrist_max_seam_velocity_change_BU_s": float(norm(steps[SEAMS-1]-steps[SEAMS-2]).max()*30)}


def main(smoke, torso_px=None):
    frozen = nload(STITCH / "inputs/frozen_tensor.npz")
    names, parents, offsets, scale = [frozen[k] for k in ("names", "parents", "offsets", "scale")]
    valid = frozen["valid"]
    wrist_chain = [idx(names, x) for x in ARM]
    sh, el, wr = wrist_chain
    right = [idx(names, x.replace("Left","Right")) for x in ARM]
    legs, torso = ([idx(names, x) for x in keys] for keys in (LEGS, TORSO))
    mean, std, f_in = (frozen[k] for k in ("mean", "std", "features"))
    fix = nload(BOX / "fixed_ik/motion.npz")
    ref, proxy = fix["global_positions"]/scale, fix["wrist_proxy"]/scale
    fit_ref_fk, _, local_in, _, _ = motion_from_features(f_in, parents, offsets)
    np.testing.assert_allclose(fit_ref_fk[:-1] / scale, ref[:-1], atol=2e-6)
    print("official-rig input FK difference vs adapter world BU", np.max(abs(fit_ref_fk[:-1]/scale-ref[:-1])))
    masks, raw_features, conditions = {}, {}, []
    for branch in ("hard", "conditioned"):
        for tag in (("dense_42",) if smoke else GROUPS):
            win, keep, entries = condition_metrics(tag, branch, names, mean, std, valid, smoke)
            conditions.extend(entries)
            raw_features[(branch, tag)] = np.concatenate([win[0], *(a[15:] for a in win[1:])])
            masks[(branch, tag)] = np.append(np.concatenate([keep[0], *(m[15:] for m in keep[1:])]), False)
    if smoke:
        historical = nload(BOX / "dense_42/motion.npz")
        actual, ric, *_ = motion_from_features(raw_features[("hard","dense_42")], parents, offsets)
        np.testing.assert_allclose(actual[:-1], historical["global_positions"][:60], atol=1e-6)
        print("model window smoke PASS", conditions, "S0 RIC/FK gap BU", norm(ric[0, wr]-actual[0, wr])/scale)
        return

    rig = np.load(BOX / "rig52/cond.npy", allow_pickle=True).item()["XBot52"]
    edges = np.asarray(rig["edge_indexs"])
    expected = {(j, int(p)) for j, p in enumerate(parents) if j} | {(int(p), j) for j, p in enumerate(parents) if j}
    assert set(map(tuple, edges.T)) == expected
    graph = {"edge_index_shape": list(edges.shape), "graph_distance_shape": list(np.shape(rig["joint_graph_dists"])),
             "joint_depth_shape": list(np.shape(rig["joint_depths"])), "spectral_features_shape": list(np.shape(rig["spectral_feats"])),
             "verified_bidirectional_parent_edges": len(expected), "edges": edges.T.tolist()}
    kinetic = {j: np.flatnonzero(parents == j).tolist() for j in range(52)}
    save_csv("unimate_audit/joint_mapping_audit.csv", [
        {"slot": j, "name": names[j] if j < 52 else "", "effective": j < 52,
         "self_RIC_channels": "0:3" if 0 < j < 52 else "", "parent_slot": parents[j] if j < 52 else "",
         "encoded_rotation_owner": ("facing" if j == 0 else names[parents[j]]) if j < 52 else "",
         "rotation_copies_decoded_from_child_slots": "|".join(str(v) for v in kinetic[j]) if j < 52 else "",
         "zero_padded_known": j >= 52, "history_original_wrist_external": j == wr} for j in range(71)])
    save_json("unimate_audit/model_input_audit.json", {
        "source_tensor_shape": list(f_in.shape), "sampler_tensor_shape": [1,71,12,60],
        "joints_effective": len(names), "joints_zero_padded_in_known_tensor": 19, "names_actual_BFS": names.tolist(),
        "graph": graph, "scale_frozen_BU_to_model": float(scale), "scaled_channels": [0,1,2,9,10,11],
        "slot_layout": {"root": idx(names,"Hips"), "left_arm_chain": wrist_chain, "right_arm_chain": right,
                        "left_shoulder_copies": kinetic[sh], "left_elbow_copies": kinetic[el], "left_wrist_copies": kinetic[wr]},
        "normalization_mean": mean.tolist(), "normalization_std": std.tolist(),
        "channels": {"joint_RIC": [0,1,2], "rotation_copies": [3,4,5,6,7,8], "frame_displacement": [9,10,11],
                     "root_height": 1, "root_facing": [3,4,5,6,7,8], "root_horizontal_displacement": [9,11]},
        "checkpoint": read_json(BOX / "dense_42/status.json")["checkpoint_sha256"],
        "terminal": "feature S369 holds angles/height at S370, integrates horizontal velocity. No S370 keep slot."})
    save_json("unimate_audit/condition_audit.json", {"windows": conditions,
        "interpretation": "External root height/facing and wrist RIC only. Historical sliding windows can also lock overlap from prior generated motion. Reencoded blend RIC is derived from FK."})

    all_gap, all_quality, all_timing, all_drift, all_numeric, source_dirs, all_decomps = [], [], [], [], {}, [], []
    source_rows = csv_read(KEYS)
    for src in source_rows:
        sh_2, el_2, wr_2 = [np.array([float(src[k+"_x_px"]), float(src[k+"_y_px"])]) if src[k+"_x_px"] else None
                              for k in ("shoulder", "elbow", "wrist")]
        source_dirs.append({"S": int(src["S"]), "upper_elevation_image_deg": angle(el_2-sh_2,[0,1]) if el_2 is not None else "",
                            "fore_elevation_image_deg": angle(wr_2-el_2,[0,1]) if wr_2 is not None and el_2 is not None else "",
                            "shoulder_wrist_elevation_image_deg": angle(wr_2-sh_2,[0,1]) if wr_2 is not None else "",
                            "elbow_flexion_image_deg": angle(el_2-sh_2,wr_2-el_2) if wr_2 is not None and el_2 is not None else ""})
    save_csv("comparison/source_action_keyframes.csv", source_dirs)
    time_evidence = read_json(RUN / "source_audit/transform_matrices.json")
    camera = [np.array(item["bbox_basis_to_source_pixels"]) for item in time_evidence["camera_fits"]]
    can_to_bbox = np.linalg.inv(np.array(time_evidence["adapter_world_to_native_canonical"])
                                @ np.array(time_evidence["bbox_to_adapter_display_registration_only"]))
    from source_audit import project
    source_scores, source_angle_scores = [], []
    for tag, path in history_paths():
        motion = nload(path / "motion.npz")
        assert np.array_equal(motion["source_indices"], S) and motion["fps"] == 30
        assert np.array_equal(motion["joint_names"], names) and np.array_equal(motion["parents"], parents)
        readbacks = {}
        for fmt in ("glb", "fbx"):
            archive = nload(path / f"readback_{fmt}.npz")
            arr = archive["global_positions"]
            assert arr.shape == motion["global_positions"].shape
            readbacks[fmt] = arr
        xyz = motion["global_positions"] / scale
        all_numeric[tag] = xyz
        rate = quality_row(tag, xyz, ref, proxy, valid, parents, offsets / scale, wrist_chain)
        rate["fbx_fk_max_Bone_residual_BU"] = np.max(abs(norm(readbacks["fbx"][:,1:]-readbacks["fbx"][:,parents[1:]])-norm(offsets[1:])/scale))
        rate["glb_fk_max_Bone_residual_BU"] = np.max(abs(norm(readbacks["glb"][:,1:]-readbacks["glb"][:,parents[1:]])-norm(offsets[1:])/scale))
        all_quality.append(rate)
        left, upper, fore = xyz[:, wr]-xyz[:,sh], xyz[:,el]-xyz[:,sh], xyz[:,wr]-xyz[:,el]
        elevations = angle(left, [0,-1,0])
        start, end = longest_episode(elevations, 30)
        angles = angle(upper, [0,-1,0])
        max_height = int(np.argmax((xyz[:, wr] - xyz[:, sh])[:, 1]))
        all_timing.append({"method": tag, "peak_wrist_y_S": max_height, "peak_wrist_y_time_sec": max_height/30,
                           "peak_wrist_y_relative_to_shoulder_BU": (xyz[:,wr]-xyz[:,sh])[max_height, 1],
                           "peak_upper_elevation_S": int(angles.argmax()), "peak_upper_elevation_deg": angles.max(),
                           "peak_elevation_S": int(elevations.argmax()), "peak_shoulder_wrist_elevation_deg": elevations.max(),
                           "longest_30deg_from_initial_start_S": start, "longest_30deg_from_initial_end_S": end,
                           "start_s": None if start is None else start/30, "end_s": None if end is None else end/30})
        relative = xyz - xyz[:, :1]
        local = qmatrix(motion["local_rotations"])
        for group, joints in (("right_arm", right), ("legs", legs), ("torso", torso)):
            d = norm(relative[:,joints]-relative[:1,joints])
            l = rotation_angle(local[:,joints] @ local[:1,joints].transpose(0, 1, 3, 2))
            all_drift.append({"method": tag, "group": group, "frames": len(S), "root_relative_joint_rms_from_S0_BU": rms(d),
                              "root_relative_joint_max_from_S0_BU": d.max(), "local_rotation_p95_from_S0_deg": np.percentile(l, 95),
                              "root_world_horizontal_rms_from_S0_BU": rms(norm(xyz[:,0,[0,2]]-xyz[0,0,[0,2]])),
                              "root_world_vertical_range_BU": np.ptp(xyz[:,0,1]),
                              "left_wrist_crosses_torso_sagittal_plane_frames": "",
                              "right_wrist_crosses_torso_sagittal_plane_frames": "", "both_cross_same_frame_frames": "",
                              "arm_segments_within_0_08_BU_frames": ""})
        directions = unit(xyz[:,sh]-xyz[:,right[0]])
        midpoint = (xyz[:,sh]+xyz[:,right[0]])/2
        lcross = np.sum((xyz[:, wr]-midpoint)*directions, axis=1) < 0
        rcross = np.sum((xyz[:, right[-1]]-midpoint)*directions, axis=1) > 0
        alphas = np.linspace(0,1,41)
        def arm_points(chain):
            a,b,c = (xyz[:,j,None] for j in chain)
            return np.concatenate((a+alphas[None,:,None]*(b-a), b+alphas[None,1:,None]*(c-b)), axis=1)
        separation = norm(arm_points(wrist_chain)[:,:,None,:] - arm_points(right)[:,None,:,:]).min(axis=(1,2))
        all_drift.append({"method": tag, "group": "crossing_diagnostic", "frames": len(S),
                          "root_relative_joint_rms_from_S0_BU": "", "root_relative_joint_max_from_S0_BU": "",
                          "local_rotation_p95_from_S0_deg": "", "root_world_horizontal_rms_from_S0_BU": "", "root_world_vertical_range_BU": "",
                          "left_wrist_crosses_torso_sagittal_plane_frames": int(lcross.sum()),
                          "right_wrist_crosses_torso_sagittal_plane_frames": int(rcross.sum()),
                          "both_cross_same_frame_frames": int((lcross & rcross).sum()),
                          "arm_segments_within_0_08_BU_frames": int((separation < .08).sum())})
        for row in source_rows:
            s = int(row["S"])
            P = ((camera[s//2]+camera[(s+1)//2])/2) @ can_to_bbox
            image = project(P, xyz[s,wrist_chain])
            source_image = []
            for j, k in enumerate(("shoulder","elbow","wrist")):
                x, y = row[k+"_x_px"], row[k+"_y_px"]
                source_image.append(np.array([float(x), float(y)]) if x else None)
                error = norm(image[j]-source_image[j]) if x else None
                source_scores.append({"method": tag, "S": s, "joint": k, "status": row[k+"_status"],
                                      "projected_x_px": image[j,0], "projected_y_px": image[j,1],
                                      "registered_distance_px": error,
                                      "registered_distance_per_torso_height": error/torso_px if x else ""})
            for a, b, label in ((0, 1, "upper_arm"), (1, 2, "forearm"), (0, 2, "shoulder_to_wrist")):
                if source_image[a] is None or source_image[b] is None:
                    continue
                actual = source_image[b]-source_image[a]
                reconstructed = image[b]-image[a]
                source_angle_scores.append({"method": tag, "S": s, "segment": label,
                                            "source_image_elevation_deg": angle(actual, [0, 1]),
                                            "registered_image_elevation_deg": angle(reconstructed, [0, 1]),
                                            "registered_image_direction_error_deg": angle(actual, reconstructed)})

        if tag in ("fixed_ik", "linear_fixed_ik"):
            target = proxy.copy()
            if tag == "linear_fixed_ik":
                anchors = fix["anchor_frames"]
                target = np.column_stack([np.interp(S, anchors, proxy[anchors,k]) for k in range(3)])
                assert np.max(abs(target[anchors]-proxy[anchors])) < 1e-12
            rows = []
            for s in S:
                rows.append({"S": int(s), "time_s": s/30, "observed_support": bool(valid[s]),
                             "sparse_anchor": bool(s in fix["anchor_frames"]) if tag == "linear_fixed_ik" else False,
                             **xyz_row("shoulder", xyz[s,sh]), **xyz_row("elbow", xyz[s,el]), **xyz_row("wrist", xyz[s,wr]),
                             **xyz_row("upper_direction", unit(upper)[s]), **xyz_row("fore_direction", unit(fore)[s]),
                             **xyz_row("ik_target", target[s]), "target_ik_residual_BU": norm(xyz[s,wr]-target[s]),
                             "source_proxy_residual_BU": norm(xyz[s,wr]-proxy[s]),
                             "upper_bone_error_BU": norm(upper[s])-norm(offsets[el])/scale,
                             "fore_bone_error_BU": norm(fore[s])-norm(offsets[wr])/scale,
                             "elbow_flexion_deg": angle(upper[s],fore[s])})
            save_csv(f"baselines/{'full_frame_ik' if tag == 'fixed_ik' else 'sparse_linear_ik'}/arm_chain.csv",rows)
            continue

        external_variant = tag.removeprefix("overlap_blend_").removeprefix("conditioned_sliding_")
        is_blend, is_sliding = tag.startswith("overlap_blend"), tag.startswith("conditioned_sliding")
        branch = "conditioned" if is_sliding else "hard"
        raw = raw_features[(branch, external_variant)]
        preserved = masks[(branch, external_variant)]
        if is_blend:
            ric = motion["reencoded_ric"]/scale
            facing = qmatrix(motion["facing"])
            raw_ric_local = None
        else:
            decoded, ric, decoded_local, _, hml = motion_from_features(raw,parents,offsets)
            facing = hml[:,0]
            raw_ric_local = np.vstack((raw[:,wr,:3], raw[-1:,wr,:3]))/scale
            if is_sliding:
                ric = motion["ric"]
                # Conditioned stitching uses a stored trajectory anchor / terminal facing.
                # The exported local rotations remain the HML decode of the retained features.
                assert np.max(rotation_angle(local[:-1] @ decoded_local[:-1].transpose(0,1,3,2))) < .01
                facing = qmatrix(motion["facing"])
            else:
                np.testing.assert_allclose(decoded/scale,xyz,atol=1e-6)
            ric = ric/scale
        ric_gap = ric[:,wr] - xyz[:,wr]
        root_displacement = xyz[:,0]-ref[:,0]
        decomp = {"method": tag, "ric_provenance": "FK re-encoded" if is_blend else "model RIC",
                  "valid_poses": int(valid.sum()), "external_wrist_source_frames": int(preserved.sum()) if not is_blend else 0,
                  "valid_ric_absolute_rms_BU": rms(norm((ric[:,wr]-proxy)[valid])),
                  "valid_ric_root_relative_rms_BU": rms(norm((ric[:,wr]-proxy-root_displacement)[valid])),
                  "valid_fk_absolute_rms_BU": rms(norm((xyz[:,wr]-proxy)[valid])),
                  "valid_fk_root_relative_rms_BU": rms(norm((xyz[:,wr]-proxy-root_displacement)[valid])),
                  "valid_ric_fk_rms_BU": rms(norm(ric_gap[valid])),
                  "masked_ric_root_relative_rms_BU": rms(norm((ric[:,wr]-proxy-root_displacement)[preserved])) if not is_blend else "",
                  "masked_fk_root_relative_rms_BU": rms(norm((xyz[:,wr]-proxy-root_displacement)[preserved])) if not is_blend else "",
                  "valid_root_xz_rms_BU": rms(norm(root_displacement[valid][:,[0,2]]))}
        arm_replaced = local.copy()
        arm_replaced[:, [sh,el]] = local_in[:, [sh,el]]
        entire_chain_replaced = arm_replaced.copy()
        p = parents[sh]
        while p >= 0:
            entire_chain_replaced[:,p] = local_in[:,p]
            p = parents[p]
        arm_fk, _ = fk(arm_replaced, xyz[:,0], parents, offsets/scale)
        chain_fk, _ = fk(entire_chain_replaced, xyz[:,0], parents, offsets/scale)
        decomp.update({"replace_arm_rotations_same_root_valid_rms_BU": rms(norm((arm_fk[:,wr]-proxy-root_displacement)[valid])),
                       "replace_all_ancestor_rotations_same_root_valid_rms_BU": rms(norm((chain_fk[:,wr]-proxy-root_displacement)[valid])),
                       "local_left_shoulder_valid_median_angle_vs_input_deg": float(np.median(rotation_angle(local[:,sh]@local_in[:,sh].transpose(0,2,1))[valid])),
                       "local_left_elbow_valid_median_angle_vs_input_deg": float(np.median(rotation_angle(local[:,el]@local_in[:,el].transpose(0,2,1))[valid])),
                       "pelvis_vs_facing_degree_p95": float(np.percentile(rotation_angle(local[:,0]@facing),95))})
        all_decomps.append(decomp)
        for s in S:
            all_gap.append({"method": tag, "S": int(s), "source_supported": bool(valid[s]), "has_feature_row": bool(s < 370),
                            "external_wrist_RIC_lock": bool(preserved[s] and not is_blend), "ric_provenance": decomp["ric_provenance"],
                            **xyz_row("raw_wrist_ric_channels_BU", np.full(3,np.nan) if raw_ric_local is None else raw_ric_local[s]),
                            **xyz_row("wrist_ric_world_BU",ric[s,wr]), **xyz_row("wrist_fk_world_BU",xyz[s,wr]),
                            **xyz_row("source_proxy_world_BU",proxy[s]), **xyz_row("ric_minus_fk_BU",ric_gap[s]),
                            **xyz_row("fk_root_world_BU",xyz[s,0]), **xyz_row("root_minus_source_root_BU",root_displacement[s]),
                            "ric_fk_distance_BU": norm(ric_gap[s]), "ric_absolute_proxy_error_BU": norm(ric[s,wr]-proxy[s]),
                            "fk_absolute_proxy_error_BU": norm(xyz[s,wr]-proxy[s]),
                            "ric_translation_aligned_proxy_error_BU": norm(ric[s,wr]-proxy[s]-root_displacement[s]),
                            "fk_translation_aligned_proxy_error_BU": norm(xyz[s,wr]-proxy[s]-root_displacement[s]),
                            "root_facing_yaw_deg": heading(facing[s].T), "pelvis_yaw_deg": heading(local[s,0]),
                            **quat_row("shoulder_local",local[s,sh]), **quat_row("elbow_local",local[s,el]),
                            **quat_row("wrist_local",local[s,wr]),
                            **xyz_row("same_root_arm_replaced_wrist_BU",arm_fk[s,wr]),
                            **xyz_row("same_root_chain_replaced_wrist_BU",chain_fk[s,wr])})
    save_csv("comparison/fidelity_metrics.csv", all_quality)
    save_csv("comparison/action_timing.csv",all_timing)
    save_csv("comparison/limb_drift.csv",all_drift)
    save_csv("comparison/source_keyframe_errors.csv",source_scores)
    save_csv("comparison/source_keyframe_angles.csv",source_angle_scores)
    save_csv("unimate_audit/ric_fk_gap.csv",all_gap)
    save_csv("unimate_audit/ric_fk_summary.csv",all_decomps)
    np.savez_compressed(RUN / "intermediate/audited_positions.npz", names=names, parents=parents, proxy=proxy, **all_numeric)
    print("historical methods audited",len(all_quality),"wrist decomposition rows",len(all_gap),
          "hard Dense-42", all_decomps[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    csv_torso = None if args.smoke else csv_read(RUN / "input_quality/proxy_error.csv")[0]["S0_projected_torso_bbox_height_px"]
    main(args.smoke, None if csv_torso is None else float(csv_torso))
