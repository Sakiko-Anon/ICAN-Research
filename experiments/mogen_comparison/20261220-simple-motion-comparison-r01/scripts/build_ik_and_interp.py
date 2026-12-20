#!/usr/bin/env python3
"""Build M5 (Direct split-limb IK/FK), M6 (Linear SLERP), M7 (Smooth PCHIP), and UniMate 52-joint inputs.

Strictly preserves X-Bot 52-joint T-pose Rest Pose (never treats frame 0 as zero rotation!).
All timelines are exact 30 FPS with zero speed warping.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")
STATS_NPY = UNI / "outputs/unimate_uniml3d_f60_v3/dataset_stats.npy"


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def align_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix mapping unit vector a -> unit vector b."""
    a, b = unit(a), unit(b)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1.0 - 1e-10:
        return np.eye(3)
    if d < -1.0 + 1e-10:
        axis = unit(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]))
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    q = np.r_[np.cross(a, b), 1.0 + d]
    return Rotation.from_quat(q).as_matrix()


def fk_52(local_wxyz: np.ndarray, root_pos: np.ndarray, offsets: np.ndarray, parents: np.ndarray):
    """Exact forward kinematics preserving X-Bot rest bone lengths."""
    T, J = local_wxyz.shape[:2]
    gpos = np.empty((T, J, 3), dtype=np.float64)
    grot = np.empty((T, J, 3, 3), dtype=np.float64)
    for j in range(J):
        r = Rotation.from_quat(local_wxyz[:, j, [1, 2, 3, 0]]).as_matrix()
        p = int(parents[j])
        if p < 0:
            grot[:, j] = r
            gpos[:, j] = root_pos
        else:
            grot[:, j] = grot[:, p] @ r
            gpos[:, j] = gpos[:, p] + np.einsum("tij,j->ti", grot[:, p], offsets[j])
    return gpos, grot


def make_quat_hemisphere_continuous(q_wxyz: np.ndarray) -> np.ndarray:
    out = q_wxyz.copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0:
            out[t] = -out[t]
    return out


def slerp_resample_quats(src_t: np.ndarray, src_q_wxyz: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """Per-joint shortest-path SLERP resampling with constant hold outside [src_t[0], src_t[-1]]."""
    T_dst = len(dst_t)
    J = src_q_wxyz.shape[1]
    t_clamped = np.clip(dst_t, src_t[0], src_t[-1])
    out = np.zeros((T_dst, J, 4), dtype=np.float64)
    for j in range(J):
        q_xyzw = make_quat_hemisphere_continuous(src_q_wxyz[:, j])[:, [1, 2, 3, 0]]
        if np.max(np.abs(q_xyzw - q_xyzw[0])) < 1e-10:
            out[:, j] = q_xyzw[0, [3, 0, 1, 2]]
        else:
            sl = Slerp(src_t, Rotation.from_quat(q_xyzw))
            rq = sl(t_clamped).as_quat()[:, [3, 0, 1, 2]]
            out[:, j] = make_quat_hemisphere_continuous(rq)
    return out


def pchip_resample_quats(src_t: np.ndarray, src_q_wxyz: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """Per-joint unwrapped rotation-vector PCHIP (shape-preserving cubic Hermite) + unit renorm."""
    T_dst = len(dst_t)
    J = src_q_wxyz.shape[1]
    t_clamped = np.clip(dst_t, src_t[0], src_t[-1])
    out = np.zeros((T_dst, J, 4), dtype=np.float64)
    for j in range(J):
        q_cont = make_quat_hemisphere_continuous(src_q_wxyz[:, j])
        if np.max(np.abs(q_cont - q_cont[0])) < 1e-10:
            out[:, j] = q_cont[0]
            continue
        # Use incremental log-map rotvecs relative to q[0] so large rotations stay unwrapped!
        r0_inv = Rotation.from_quat(q_cont[0, [1, 2, 3, 0]]).inv()
        r_rel = r0_inv * Rotation.from_quat(q_cont[:, [1, 2, 3, 0]])
        rv = r_rel.as_rotvec()
        # Unwrap axis-angle flips if angle crosses pi
        for i in range(1, len(rv)):
            if np.linalg.norm(rv[i] - rv[i - 1]) > np.pi:
                ang = np.linalg.norm(rv[i])
                if ang > 1e-8:
                    alt = rv[i] * (1.0 - 2.0 * np.pi / ang)
                    if np.linalg.norm(alt - rv[i - 1]) < np.linalg.norm(rv[i] - rv[i - 1]):
                        rv[i] = alt
        if len(src_t) >= 3:
            rv_dst = np.stack([PchipInterpolator(src_t, rv[:, c])(t_clamped) for c in range(3)], axis=-1)
        else:
            rv_dst = np.stack([np.interp(t_clamped, src_t, rv[:, c]) for c in range(3)], axis=-1)
        r_dst = Rotation.from_quat(q_cont[0, [1, 2, 3, 0]]) * Rotation.from_rotvec(rv_dst)
        rq = r_dst.as_quat()[:, [3, 0, 1, 2]]
        out[:, j] = make_quat_hemisphere_continuous(rq)
    return out


def build_standing_down_rot(rest: np.ndarray, parents: np.ndarray, names: list[str], grot_base: np.ndarray):
    """Return local quaternions for natural standing arms-down pose (NOT T-pose!)."""
    out = {}
    for side, sx in (("Left", +1.0), ("Right", -1.0)):
        arm = names.index(f"mixamorig:{side}Arm")
        farm = names.index(f"mixamorig:{side}ForeArm")
        hand = names.index(f"mixamorig:{side}Hand")
        d_target = unit(np.array([sx * 0.10, -0.99, 0.02]))
        R_arm_w = align_mat(rest[farm] - rest[arm], d_target)
        R_farm_w = align_mat(rest[hand] - rest[farm], d_target)
        out[arm] = R_arm_w
        out[farm] = R_arm_w.T @ R_farm_w
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=Path, required=True)
    p.add_argument("--video", type=str, required=True)
    args = p.parse_args()

    cfg = json.loads((args.exp_dir / "config/experiment_config.json").read_text(encoding="utf-8"))
    vcfg = cfg["videos"][args.video]
    init_pose = vcfg["init_pose"]
    nb_frames = int(vcfg["nb_frames"])
    win_lo, win_hi = vcfg["unimate_window"]
    stride = int(cfg["sparse_keyframe_stride"])

    mocap_dir = args.exp_dir / "mocap" / args.video / "bbox_split"
    pi3_dir = args.exp_dir / "mocap" / args.video / "pi3_work"
    fm = json.loads((pi3_dir / "frame_mapping.json").read_text(encoding="utf-8"))
    labels = json.loads((mocap_dir / "mocap_summary.json").read_text(encoding="utf-8"))["labels"]
    axes_clean = np.load(mocap_dir / "segment_axes_clean.npy")       # (N_m, K, 3)
    centers_clean = np.load(mocap_dir / "segment_centers_clean.npy") # (N_m, K, 3)
    valid_m = np.load(mocap_dir / "valid_mask.npy")                  # (N_m, K)
    src_idx = np.asarray(fm["source_indices"], dtype=np.float64)
    n_m = len(src_idx)

    # Load canonical X-Bot 52-joint T-pose rest rig
    rig = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    # Reconstruct T-pose global rest positions from offsets
    rest = np.zeros((52, 3), dtype=np.float64)
    for j in range(52):
        p_j = int(parents[j])
        rest[j] = offsets[j] if p_j < 0 else rest[p_j] + offsets[j]

    # Map segment names -> (proximal_joint, mid_joint, distal_joint)
    LIMB_CHAINS = {
        "left_arm":  ("left_upper_arm",  "left_forearm",  "mixamorig:LeftArm",    "mixamorig:LeftForeArm",  "mixamorig:LeftHand"),
        "right_arm": ("right_upper_arm", "right_forearm", "mixamorig:RightArm",   "mixamorig:RightForeArm", "mixamorig:RightHand"),
        "right_leg": ("right_thigh",     "right_shin",    "mixamorig:RightUpLeg", "mixamorig:RightLeg",     "mixamorig:RightFoot"),
    }

    active_chains = []
    for cname, (u_seg, l_seg, j_p, j_m, j_d) in LIMB_CHAINS.items():
        if u_seg in labels and l_seg in labels:
            active_chains.append((cname, labels.index(u_seg), labels.index(l_seg), names.index(j_p), names.index(j_m), names.index(j_d)))
    assert len(active_chains) >= 1, f"No active limb chains found for {labels}"

    # Build standing baseline local rotations (arms down, legs down)
    base_local = np.zeros((52, 4), dtype=np.float64)
    base_local[:, 0] = 1.0
    if init_pose == "standing":
        arm_down_mats = build_standing_down_rot(rest, parents, names, np.eye(3))
        for j_idx, R_mat in arm_down_mats.items():
            base_local[j_idx] = Rotation.from_matrix(R_mat).as_quat()[[3, 0, 1, 2]]

    # Build MoCap-rate local quaternions (M5 at MoCap timestamps)
    local_m = np.tile(base_local[None], (n_m, 1, 1))
    valid_limb_m = np.ones(n_m, dtype=bool)
    for t in range(n_m):
        for cname, iu, il, jp, jm, jd in active_chains:
            valid_limb_m[t] &= bool(valid_m[t, iu] and valid_m[t, il])
            du = unit(axes_clean[t, iu])
            dl = unit(axes_clean[t, il])
            # World rotation of proximal & mid bones (parent of arm/leg is upright in standing/tpose)
            R_u = align_mat(rest[jm] - rest[jp], du)
            R_l = align_mat(rest[jd] - rest[jm], dl)
            # Local rotations: arm parent is Shoulder (rest=I), leg parent is Hips (rest=I)
            local_m[t, jp] = Rotation.from_matrix(R_u).as_quat()[[3, 0, 1, 2]]
            local_m[t, jm] = Rotation.from_matrix(R_u.T @ R_l).as_quat()[[3, 0, 1, 2]]
    for j in range(52):
        local_m[:, j] = make_quat_hemisphere_continuous(local_m[:, j])

    # Resample to exact 30 FPS timeline (NO speed change!)
    dst_t = np.arange(nb_frames, dtype=np.float64)
    local_m5 = slerp_resample_quats(src_idx, local_m, dst_t)

    # Determine per-frame validity on 30 FPS timeline
    # A 30fps frame t is OBSERVED iff both bracketing mocap frames are observed!
    valid_30 = np.zeros(nb_frames, dtype=bool)
    frame_prov = []
    for t in range(nb_frames):
        lo_i = int(np.searchsorted(src_idx, t, side="right") - 1)
        lo_i = max(0, min(lo_i, n_m - 1))
        hi_i = min(lo_i + 1, n_m - 1)
        exact = (abs(src_idx[lo_i] - t) < 1e-6)
        ok = bool(valid_limb_m[lo_i] and (exact or valid_limb_m[hi_i]))
        valid_30[t] = ok
        frame_prov.append({
            "frame_30": t,
            "timestamp_s": round(t / 30.0, 6),
            "mocap_lo": lo_i,
            "mocap_hi": hi_i,
            "src_lo": int(src_idx[lo_i]),
            "src_hi": int(src_idx[hi_i]),
            "observed": ok,
            "timeline_source": "ORIGINAL_SAMPLE" if (exact and ok) else ("RESAMPLED_SLERP" if ok else "INTERP_OCCLUDED"),
        })

    # Shared root (grounded at X-Bot rest Hips height; record raw torso drift separately!)
    root_pos = np.tile(rest[0][None], (nb_frames, 1))
    # For standing-idle or tiny drifts, compute raw torso drift for reporting
    torso_i = labels.index("torso")
    torso_c = centers_clean[:, torso_i]
    raw_torso_drift_max = float(np.linalg.norm(torso_c - torso_c[0], axis=-1).max())

    # Exact FK for M5
    gpos_m5, _ = fk_52(local_m5, root_pos, offsets, parents)
    bone_lens_rest = np.linalg.norm(offsets[1:], axis=-1)
    bone_err_m5 = float(np.max(np.abs(np.linalg.norm(gpos_m5[:, 1:] - gpos_m5[:, parents[1:]], axis=-1) - bone_lens_rest)))
    assert bone_err_m5 < 1e-6, bone_err_m5

    # Choose shared sparse keyframes (IDENTICAL for M3, M6, M7!)
    cand = set(range(0, nb_frames, stride))
    cand.update([0, nb_frames - 1, win_lo, win_hi - 1])
    # Also ensure window-internal stride points exist
    cand.update(range(win_lo, win_hi, stride))
    anchors = sorted(i for i in cand if 0 <= i < nb_frames and valid_30[i])
    if len(anchors) < 2:
        # Fallback if very low valid coverage (still recorded explicitly!)
        anchors = sorted(i for i in cand if 0 <= i < nb_frames)
    anchors_arr = np.asarray(anchors, dtype=np.int32)
    t_anc = anchors_arr.astype(np.float64)

    # M6: Linear (SLERP per joint)
    local_m6 = slerp_resample_quats(t_anc, local_m5[anchors_arr], dst_t)
    gpos_m6, _ = fk_52(local_m6, root_pos, offsets, parents)

    # M7: Smooth (PCHIP rotvec per joint)
    local_m7 = pchip_resample_quats(t_anc, local_m5[anchors_arr], dst_t)
    gpos_m7, _ = fk_52(local_m7, root_pos, offsets, parents)

    # Save M5, M6, M7 full-length AND single-window NPZs
    inter_dir = args.exp_dir / "intermediate" / args.video
    inter_dir.mkdir(parents=True, exist_ok=True)
    for tag, loc, gp in (("M5_direct_ik", local_m5, gpos_m5), ("M6_linear", local_m6, gpos_m6), ("M7_smooth", local_m7, gpos_m7)):
        out_dir = args.exp_dir / "animations" / args.video / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "motion.npz",
            global_positions=gp,
            local_rotations=loc,
            joint_names=np.asarray(names),
            parents=parents,
            tpos_offsets=offsets,
            fps=30,
            source_indices=np.arange(nb_frames),
            valid_30=valid_30,
            anchor_frames=anchors_arr,
        )
        # Single-window slice
        wdir = args.exp_dir / "animations" / args.video / f"{tag}_win60"
        wdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            wdir / "motion.npz",
            global_positions=gp[win_lo:win_hi],
            local_rotations=loc[win_lo:win_hi],
            joint_names=np.asarray(names),
            parents=parents,
            tpos_offsets=offsets,
            fps=30,
            source_indices=np.arange(win_lo, win_hi),
            valid_30=valid_30[win_lo:win_hi],
            anchor_frames=anchors_arr[(anchors_arr >= win_lo) & (anchors_arr < win_hi)] - win_lo,
        )

    # Build UniMate native 52-joint motion features (exact same function as Box2UniMate_A!)
    sys.path.insert(0, str(UNI))
    from Animation import Animation, positions_global
    from Quaternions import Quaternions
    from data_process.utils.skeleton import canonicalize_anim, get_root_facing_quat
    from unimate.utils.motion_utils import compute_rots_from_tpos, compute_unimate_motion_feats
    from unimate.dataset.transforms import apply_normalization

    # Note: UniMate expects N frames -> N-1 features!
    coord = np.broadcast_to(offsets, (nb_frames, 52, 3)).copy()
    coord[:, 0] = root_pos
    anim = Animation(
        rotations=Quaternions(local_m5),
        positions=coord,
        offsets=offsets,
        parents=parents,
        orients=Quaternions.id(0),
    )
    fk_chk = positions_global(anim)
    fk_err = float(np.max(np.abs(fk_chk - gpos_m5)))
    assert fk_err < 1e-5, fk_err
    face = [names.index("mixamorig:RightUpLeg"), names.index("mixamorig:LeftUpLeg")]
    can_anim, _, _, _ = canonicalize_anim(
        anim, face, body_axis=False, root_pose_init_xz=None, ground_height=None,
        scale_method="diameter", scale_factor=1.0
    )
    can_pos = positions_global(can_anim)
    facing = get_root_facing_quat(can_pos, face, body_axis=False)
    tpos_id = Quaternions(np.broadcast_to([1.0, 0.0, 0.0, 0.0], local_m5.shape).copy())
    rebased = compute_rots_from_tpos(tpos_id, can_anim.rotations, parents)
    feats = np.asarray(compute_unimate_motion_feats(can_pos, rebased, parents, facing), dtype=np.float32)
    assert feats.shape == (nb_frames - 1, 52, 12) and np.isfinite(feats).all()

    stats = np.load(STATS_NPY, allow_pickle=True).item()["mixamo"]
    means = np.tile(stats["mean_local"], (52, 1))
    means[0] = stats["mean_root"]
    std = np.tile(stats["std_local"], (52, 1))
    std[0] = stats["std_root"]
    norm = apply_normalization(feats, means, std)

    # Save UniMate condition package
    np.savez_compressed(
        inter_dir / "unimate_features.npz",
        features=feats,
        normalized=norm,
        canonical_global_positions=can_pos,
        mean=means,
        std=std,
        joint_names=np.asarray(names),
        parents=parents,
        tpos_offsets=offsets,
        valid_30=valid_30,
        anchor_frames=anchors_arr,
        active_end_effectors=np.asarray([jd for (_, _, _, _, _, jd) in active_chains], dtype=np.int32),
        active_chains=np.asarray([[jp, jm, jd] for (_, _, _, jp, jm, jd) in active_chains], dtype=np.int32),
        fps=30,
    )

    with (inter_dir / "frame_provenance_30fps.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(frame_prov[0].keys()))
        wr.writeheader()
        wr.writerows(frame_prov)

    meta = {
        "video": args.video,
        "init_pose": init_pose,
        "nb_frames": nb_frames,
        "unimate_window": [win_lo, win_hi],
        "n_mocap_frames": n_m,
        "active_chains": [c[0] for c in active_chains],
        "valid_30_count": int(valid_30.sum()),
        "valid_30_pct": round(100.0 * float(valid_30.mean()), 2),
        "sparse_stride": stride,
        "n_sparse_anchors": int(len(anchors_arr)),
        "sparse_anchors": anchors_arr.tolist(),
        "raw_torso_drift_max_pi3": round(raw_torso_drift_max, 5),
        "bone_length_max_err_m5": bone_err_m5,
        "fk_roundtrip_err_unimate": fk_err,
        "unimate_features_shape": list(feats.shape),
        "rest_pose_note": "X-Bot T-pose rest pose preserved; standing videos apply ~84 deg shoulder rotation at frame 0 (NOT zero rotation).",
    }
    (inter_dir / "ik_interp_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
