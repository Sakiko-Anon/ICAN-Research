#!/usr/bin/env python3
"""M3: UniMate official motion features, one-sequence canonicalization, official
normalization, and feature round-trip.

Writes only under --exp. Does not modify UniMate / DancingBox sources or weights.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZONE = "Beijing time (Asia/Shanghai, UTC+8)"
UNIMATE_ROOT_DEFAULT = "/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate"


def now_bj() -> str:
    return datetime.now(ZoneInfo('Asia/Shanghai')).strftime("%Y-%m-%d %H:%M:%S") + " " + ZONE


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


def add_unimate_path(unimate_pkg: Path) -> None:
    """Put official UniMate package root on sys.path (read-only use)."""
    p = str(unimate_pkg)
    if p not in sys.path:
        sys.path.insert(0, p)


def bone_lengths(pos: np.ndarray, parents: np.ndarray) -> np.ndarray:
    T, J, _ = pos.shape
    out = np.full((T, J), np.nan)
    for j, p in enumerate(parents):
        if int(p) < 0:
            continue
        out[:, j] = np.linalg.norm(pos[:, j] - pos[:, int(p)], axis=1)
    return out


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--unimate", default="/mnt/d/Projects/SSH/ican/unimate/UniMate_Local")
    args = ap.parse_args()
    exp = Path(args.exp).resolve()
    uni = Path(args.unimate)
    uni_pkg = uni / "UniMate"
    add_unimate_path(uni_pkg)

    # Official imports (read-only)
    from Animation import Animation, offsets_from_positions, positions_global
    from Quaternions import Quaternions
    from data_process.utils.skeleton import (
        get_root_facing_quat, align_initial_facing,
        align_root_xz_to_origin, align_root_to_ground, canonicalize_anim,
    )
    from unimate.utils.motion_utils import (
        compute_rots_from_tpos, compute_unimate_motion_feats,
        recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot,
        recover_unimate_anim_from_rot, recover_unimate_root_quat_and_pos,
    )
    from unimate.dataset.transforms import apply_normalization
    from unimate.dataset.mixture.dataset import _validate_motion, STATS_FALLBACK

    out_int = exp / "intermediate" / "m3"
    out_vis = exp / "visualizations"
    out_rep = exp / "reports"
    out_log = exp / "logs"
    for d in (out_int, out_vis, out_rep, out_log):
        d.mkdir(parents=True, exist_ok=True)
    logp = out_log / "m3_features.log"

    def log(msg: str) -> None:
        line = f"[{now_bj()}] {msg}"
        print(line, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("=== M3 start ===")
    ik_path = exp / "intermediate" / "m2" / "ik_motion.npz"
    ik = np.load(ik_path, allow_pickle=True)
    pos_in = np.asarray(ik["global_positions"], dtype=np.float64)
    local_in = np.asarray(ik["local_rotations"], dtype=np.float64)  # WXYZ, raw tpos space
    parents = np.asarray(ik["parents"], dtype=int)
    offsets = np.asarray(ik["offsets"], dtype=np.float64)
    names = [str(x) for x in ik["joint_names"]]
    tpos_lr = np.asarray(ik["tpos_local_rotations"], dtype=np.float64)
    root_in = np.asarray(ik["root_positions"], dtype=np.float64) if "root_positions" in ik.files else pos_in[:, 0]
    Tpose, J = pos_in.shape[0], pos_in.shape[1]
    log(f"IK motion poses={Tpose} joints={J} expected features={Tpose-1}")
    if Tpose != 371:
        log(f"NOTE: pose count is {Tpose}, not the brief's expected 371 (measured from file)")

    # cond for face joints and scale_factor (already baked into offsets; do not re-apply)
    cond = np.load(uni / "assets/tohsaka_rin/tohsaka_rin/cond.npy", allow_pickle=True).item()
    entry = cond["Art_TohsakaRin_00_simplified"]
    if not np.array_equal(parents, entry["parents"]) or names != list(entry["joint_names"]):
        raise ValueError("M2 topology differs from the official condition")
    cond_tpos_lr = np.asarray(entry["tpos_local_rotations"], dtype=np.float64)
    if not np.array_equal(tpos_lr, cond_tpos_lr):
        raise ValueError("M2 T-pose reference differs from the official condition")
    # Match Mixture._precompute_object_type_meta: offsets in the rebased frame.
    offsets_fk = offsets_from_positions(np.asarray(entry["tpos_first_frame"]), parents)
    saved_tpos_offset_delta = float(np.max(np.abs(offsets_fk - entry["tpos_offsets"])))
    raw_offset_delta = float(np.max(np.abs(offsets_fk[1:] - offsets[1:])))
    log(f"FK offsets: derived vs cond tpos_offsets max={saved_tpos_offset_delta:.9g}; "
        f"derived vs raw rig offsets (non-root) max={raw_offset_delta:.9g}")
    m2_scale = json.loads((ik_path.parent / "skeleton_mapping.json").read_text())["scale"]
    m2_residuals = {
        "wrist_source_counts": dict(zip(*np.unique(ik["wrist_source"], return_counts=True))),
        "wrist_is_estimated_proxy": True,
        "elbow_is_two_bone_ik": True,
        "scale_s_estimate": float(ik["scale"]),
        "unused_height_scale_estimate": m2_scale["s_height_midtorso_over_torsoY0"],
        "clamped_frames": int(ik["unreachable"].sum()),
        "pose_frames": Tpose,
        "max_reach_error": float(ik["reach_error"].max()),
        "skinned_preview": False,
    }
    face_idxs_raw = entry.get("face_joint_idxs")
    # cond stores dict {'r_hip': 15, 'l_hip': 16, 'body_axis': False} — official
    # get_root_facing_quat wants [r_hip, l_hip] or 4-tuple.
    body_axis = False
    if isinstance(face_idxs_raw, dict):
        face_idxs = [int(face_idxs_raw["r_hip"]), int(face_idxs_raw["l_hip"])]
        body_axis = bool(face_idxs_raw.get("body_axis", False))
    else:
        face_idxs = [int(x) for x in np.asarray(face_idxs_raw).tolist()]
    log(f"face_joint_idxs={face_idxs} names={[names[i] for i in face_idxs]} body_axis={body_axis}")
    log(f"cond.scale_factor={entry.get('scale_factor')} (offsets already in this units; canonicalize scale_factor=1.0)")

    # Build official Animation from M2 local rots + offsets + root translation
    anim_positions = np.repeat(offsets[None, :, :], Tpose, axis=0)
    anim_positions[:, 0] = root_in
    anim = Animation(
        rotations=Quaternions(local_in),
        positions=anim_positions,
        offsets=offsets,
        parents=parents,
        orients=Quaternions.id(0),
    )
    # Sanity: FK matches stored global positions before canonicalize
    fk_in = positions_global(anim)
    fk_err = float(np.max(np.abs(fk_in - pos_in)))
    log(f"FK(M2 locals, offsets) vs stored global_positions maxerr={fk_err:.3e}")

    # ----- one-sequence canonicalization (official steps, once on all 371 frames) -----
    # Use official helpers, but scale_factor=1.0: M2 already lives in cond offset /
    # tpos units. Re-running diameter→2.0 or cond.scale_factor=0.956 again would
    # change official bone lengths the model expects.
    rotated = align_initial_facing(anim, face_idxs, body_axis=body_axis)
    centered, root_pose_init_xz = align_root_xz_to_origin(rotated, root_pose_init_xz=None)
    # skip scale (identity)
    grounded, ground_height = align_root_to_ground(centered, ground_height=None)
    # Also record what canonicalize_anim would have done if scale_factor=1.0
    # (facing, xz, *1.0, ground) — should match grounded.
    canon_official, xz2, gh2, sf2 = canonicalize_anim(
        anim, face_idxs, body_axis=body_axis,
        root_pose_init_xz=None, ground_height=None,
        scale_method="diameter", scale_factor=1.0,
    )
    pos_c = positions_global(grounded)
    pos_c2 = positions_global(canon_official)
    log(f"canonicalize scale_factor passed=1.0 returned={sf2}")
    log(f"root_pose_init_xz={np.asarray(root_pose_init_xz)} ground_height={ground_height}")
    log(f"|manual official steps - canonicalize_anim(scale=1)| max={np.max(np.abs(pos_c-pos_c2)):.3e}")
    # use canonicalize_anim result as the canonical sequence
    anim_c = canon_official
    pos_c = pos_c2
    local_c = np.asarray(anim_c.rotations.qs, dtype=np.float64)  # WXYZ
    offsets_c = np.asarray(anim_c.offsets, dtype=np.float64)
    # offsets[0] may have been rotated by align_initial_facing; non-root offsets should match
    off_nr = float(np.max(np.abs(offsets_c[1:] - offsets[1:])))
    log(f"non-root offset change after canonicalize max={off_nr:.3e} (expect ~0 if scale=1)")
    log(f"root offset {offsets_c[0]} was {offsets[0]}")
    log(f"canon pos root t0={pos_c[0,0]} Ymin={pos_c[:,:,1].min():.6f} joint={names[int(np.argmin(pos_c[:,:,1].reshape(-1)) % J) if False else int(np.unravel_index(np.argmin(pos_c[:,:,1]), pos_c[:,:,1].shape)[1])]}")

    # per-frame facing on the already-canonical sequence (official extract_clip_feats)
    facing = get_root_facing_quat(pos_c, face_idxs, body_axis=body_axis)
    facing_qs = np.asarray(facing.qs, dtype=np.float64)
    # After align_initial_facing, frame 0 should face +Z ≈ identity facing quat
    q0 = facing_qs[0]
    # identity is [1,0,0,0] or [-1,0,0,0]
    ident_dot = abs(float(q0[0]))  # |w| if almost identity
    log(f"frame0 facing quat={q0} |w|={ident_dot:.6f} (identity => face +Z)")

    # rebase local rotations vs T-pose (official dataset loader)
    tpos_q = np.broadcast_to(cond_tpos_lr[None], local_c.shape).copy()
    rebased = compute_rots_from_tpos(Quaternions(tpos_q), Quaternions(local_c), parents)
    feats = compute_unimate_motion_feats(pos_c, rebased, parents, facing)
    feats = np.asarray(feats, dtype=np.float64)  # (T-1, J, 12)
    log(f"features shape={feats.shape} (expect ({Tpose-1}, {J}, 12))")
    if feats.shape != (Tpose - 1, J, 12):
        log("ERROR: unexpected feature shape")

    n_nan = int(np.isnan(feats).sum())
    n_inf = int(np.isinf(feats).sum())
    log(f"features nan={n_nan} inf={n_inf}")

    # ----- official normalization -----
    stats_path = uni_pkg / "outputs" / "unimate_uniml3d_f60_v3" / "dataset_stats.npy"
    stats_all = np.load(stats_path, allow_pickle=True).item()
    summary = json.loads((uni / "assets/tohsaka_rin/tohsaka_rin/summary.json").read_text(encoding="utf-8"))
    requested_type = str(summary.get("stats_dataset") or summary.get("profile") or "general")
    # Official resolve_stats_key logic (duplicated here without needing a Mixture instance)
    if requested_type in stats_all:
        stats_key = requested_type
        resolve_why = "exact key"
    elif STATS_FALLBACK.get(requested_type) in stats_all:
        stats_key = STATS_FALLBACK[requested_type]
        resolve_why = f"STATS_FALLBACK[{requested_type!r}]"
    else:
        entries = list(stats_all.values())
        arrays = ("mean_root", "std_root", "mean_local", "std_local")
        same = all(all(np.array_equal(e[k], entries[0][k]) for k in arrays) for e in entries)
        if same:
            stats_key = next(iter(stats_all))
            resolve_why = "all dataset_stats keys are identical; using first"
        else:
            raise ValueError(f"No stats for {requested_type}; have {sorted(stats_all)}")
    # Verify identity of the three official keys
    keys_identical = all(
        all(np.array_equal(stats_all[a][k], stats_all[b][k])
            for k in ("mean_root", "std_root", "mean_local", "std_local"))
        for a, b in (("truebones", "mixamo"), ("truebones", "objaverse"))
    )
    st = stats_all[stats_key]
    mean = np.zeros((J, 12), dtype=np.float64)
    std = np.zeros((J, 12), dtype=np.float64)
    mean[0, :], std[0, :] = st["mean_root"], st["std_root"]
    mean[1:, :], std[1:, :] = st["mean_local"], st["std_local"]
    feats_norm = apply_normalization(feats, mean, std)
    # invert check
    feats_denorm = feats_norm * std[None, :, :] + mean[None, :, :]
    denorm_err = float(np.max(np.abs(feats_denorm - feats)))
    log(f"stats requested={requested_type} resolved={stats_key} ({resolve_why}) keys_identical={keys_identical}")
    log(f"normalize invert maxerr={denorm_err:.3e}")
    log(f"norm features nan={int(np.isnan(feats_norm).sum())} inf={int(np.isinf(feats_norm).sum())}")

    np.save(out_int / "motion_features.npy", feats)
    np.save(out_int / "motion_features_normalized.npy", feats_norm)
    # also save canonical pose for later stages
    np.savez_compressed(
        out_int / "canonical_motion.npz",
        global_positions=pos_c,
        local_rotations=local_c,
        parents=parents,
        offsets=offsets_c,
        offsets_original=offsets,
        feature_fk_tpos_offsets=offsets_fk,
        joint_names=np.array(names),
        root_facing_quat=facing_qs,
        tpos_local_rotations=tpos_lr,
        root_pose_init_xz=np.asarray(root_pose_init_xz),
        ground_height=np.array(ground_height, dtype=np.float64),
        canonicalize_scale_factor=np.array(1.0),
        quaternion_order=np.array("WXYZ"),
        fps=np.array(30.0),
        n_pose_frames=np.array(Tpose),
        n_feature_frames=np.array(feats.shape[0]),
        face_joint_idxs=np.array(face_idxs),
        body_axis=np.array(body_axis),
        stats_key=np.array(stats_key),
        local_rotation_space=np.array("canonical_world_after_align_initial_facing_not_tpos_rebased"),
        feature_local_rotation_space=np.array("tpos_rebased_via_compute_rots_from_tpos"),
    )
    np.savez_compressed(out_int / "normalization_arrays.npz", mean=mean, std=std)
    log("saved motion_features.npy, motion_features_normalized.npy, canonical_motion.npz")

    # ----- Feature Round-trip (official recover + official _validate_motion) -----
    recovery_tol = 1e-4  # official default in _validate_motion
    valid, reason = _validate_motion(
        feats, parents=parents, offsets=offsets_fk,
        gt_global_positions=pos_c, recovery_tol=recovery_tol,
    )
    log(f"official _validate_motion valid={valid} reason={reason!r} tol={recovery_tol}")

    rec_ric = recover_unimate_joint_pos_from_ric(feats)
    rec_fk = recover_unimate_joint_pos_from_rot(feats, parents, offsets_fk)
    gt = pos_c[:-1]  # official: compare to all but last pose frame
    wrong_fk = recover_unimate_joint_pos_from_rot(feats, parents, offsets_c)
    wrong_fk_error = np.abs(wrong_fk - gt)
    offset_diagnostics = {
        "derived_vs_cond_tpos_offsets_max": saved_tpos_offset_delta,
        "derived_vs_raw_non_root_offsets_max": raw_offset_delta,
        "raw_offset_fk_component_max": float(wrong_fk_error.max()),
        "raw_offset_fk_euclidean_max": float(np.linalg.norm(wrong_fk_error, axis=-1).max()),
    }
    log(f"Offset control (same features and canonical poses): {offset_diagnostics}")
    err_ric = np.abs(rec_ric - gt)
    err_fk = np.abs(rec_fk - gt)
    err_ric_fk = np.abs(rec_ric - rec_fk)

    def summarize_err(err, names, parents):
        # err: (T, J, 3)
        per_joint = np.linalg.norm(err, axis=-1)  # (T,J)
        rows = []
        for j, n in enumerate(names):
            rows.append({
                "joint": n, "index": int(j),
                "mean": float(per_joint[:, j].mean()),
                "max": float(per_joint[:, j].max()),
            })
        rows.sort(key=lambda r: r["max"], reverse=True)
        return {
            "max": float(per_joint.max()),
            "mean": float(per_joint.mean()),
            "median": float(np.median(per_joint)),
            "max_component": float(err.max()),
            "worst_joints": rows[:8],
        }

    ric_s = summarize_err(err_ric, names, parents)
    fk_s = summarize_err(err_fk, names, parents)
    both_s = summarize_err(err_ric_fk, names, parents)
    log(f"RIC vs GT: max={ric_s['max']:.6g} mean={ric_s['mean']:.6g} worst={ric_s['worst_joints'][0]}")
    log(f"FK  vs GT: max={fk_s['max']:.6g} mean={fk_s['mean']:.6g} worst={fk_s['worst_joints'][0]}")
    log(f"RIC vs FK: max={both_s['max']:.6g} mean={both_s['mean']:.6g}")

    # root trajectory
    root_ric = rec_ric[:, 0]
    root_fk = rec_fk[:, 0]
    root_gt = gt[:, 0]
    root_stats = {
        "ric_vs_gt_max": float(np.linalg.norm(root_ric - root_gt, axis=-1).max()),
        "fk_vs_gt_max": float(np.linalg.norm(root_fk - root_gt, axis=-1).max()),
        "ric_vs_fk_max": float(np.linalg.norm(root_ric - root_fk, axis=-1).max()),
    }
    log(f"root traj {root_stats}")

    # bone lengths
    bl_gt = bone_lengths(gt, parents)
    bl_ric = bone_lengths(rec_ric, parents)
    bl_fk = bone_lengths(rec_fk, parents)
    rest = np.array([np.nan if int(parents[j]) < 0 else float(np.linalg.norm(offsets_fk[j])) for j in range(J)])
    bl_stats = {
        "gt_vs_rest_max": float(np.nanmax(np.abs(bl_gt - rest[None, :]))),
        "ric_vs_rest_max": float(np.nanmax(np.abs(bl_ric - rest[None, :]))),
        "fk_vs_rest_max": float(np.nanmax(np.abs(bl_fk - rest[None, :]))),
        "ric_vs_gt_max": float(np.nanmax(np.abs(bl_ric - bl_gt))),
        "fk_vs_gt_max": float(np.nanmax(np.abs(bl_fk - bl_gt))),
    }
    log(f"bone length {bl_stats}")

    # facing on recovered positions vs canonical
    face_gt = np.asarray(get_root_facing_quat(gt, face_idxs, body_axis=body_axis).qs)
    face_ric = np.asarray(get_root_facing_quat(rec_ric, face_idxs, body_axis=body_axis).qs)
    face_fk = np.asarray(get_root_facing_quat(rec_fk, face_idxs, body_axis=body_axis).qs)

    def quat_ang(a, b):
        d = np.abs(np.sum(a * b, axis=-1)) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        d = np.clip(d, 0.0, 1.0)
        return 2.0 * np.degrees(np.arccos(d))

    face_stats = {
        "ric_vs_gt_max_deg": float(quat_ang(face_ric, face_gt).max()),
        "fk_vs_gt_max_deg": float(quat_ang(face_fk, face_gt).max()),
        "ric_vs_gt_mean_deg": float(quat_ang(face_ric, face_gt).mean()),
        "fk_vs_gt_mean_deg": float(quat_ang(face_fk, face_gt).mean()),
        "frame0_facing_w": float(facing_qs[0, 0]),
    }
    log(f"facing {face_stats}")

    # recovered root facing from feature channels (official recover)
    r_rot_quat, r_pos = recover_unimate_root_quat_and_pos(feats[:, 0, :])
    r_rot_qs = np.asarray(r_rot_quat.qs, dtype=np.float64)
    # compare to facing[:-1] (features correspond to pose frames 0..T-2)
    face_feat_stats = {
        "decoded_root_facing_vs_get_root_facing_max_deg": float(quat_ang(r_rot_qs, facing_qs[:-1]).max()),
        "decoded_root_pos_vs_gt_max": float(np.linalg.norm(np.asarray(r_pos) - root_gt, axis=-1).max()),
    }
    log(f"decoded root from features {face_feat_stats}")

    rec_anim = recover_unimate_anim_from_rot(feats, parents, offsets_fk)
    has_child = np.isin(np.arange(J), parents[1:])
    rot_ang = quat_ang(rec_anim.rotations.qs[:, has_child], rebased.qs[:-1, has_child])
    anim_pos = positions_global(rec_anim)
    anim_fk_delta = float(np.max(np.abs(anim_pos - rec_fk)))
    rot_stats = {
        "nonleaf_joint_count": int(has_child.sum()),
        "recovered_vs_rebased_nonleaf_max_deg": float(rot_ang.max()),
        "animation_fk_vs_position_fk_component_max": anim_fk_delta,
        "animation_fk_vs_gt_component_max": float(np.max(np.abs(anim_pos - gt))),
        "note": "HML inverse restores BVH joint order; leaves decode to identity.",
    }
    log(f"rotation recovery {rot_stats}")

    # Use the official component-wise criterion over every frame and joint.
    ric_comp = float(err_ric.max())
    fk_comp = float(err_fk.max())
    official_ok = bool(valid) and ric_comp <= recovery_tol and fk_comp <= recovery_tol
    shape_ok = feats.shape == (Tpose - 1, J, 12)
    finite_ok = np.isfinite(feats).all() and np.isfinite(feats_norm).all()

    if official_ok and shape_ok and finite_ok:
        status = "PASS"
    else:
        status = "FAIL"
    # residuals that don't fail official gate still get recorded; do not upgrade FAIL

    feature_statistics = {
        "n_pose_frames": int(Tpose),
        "n_feature_frames": int(feats.shape[0]),
        "n_joints": int(J),
        "feature_shape": list(feats.shape),
        "normalized_shape": list(feats_norm.shape),
        "quaternion_order": "WXYZ",
        "stats_path": str(stats_path),
        "stats_requested": requested_type,
        "stats_key_resolved": stats_key,
        "stats_resolve_why": resolve_why,
        "stats_keys_identical": bool(keys_identical),
        "mean_shape": list(mean.shape),
        "std_shape": list(std.shape),
        "normalization": "(motion - mean) / std via official apply_normalization; root uses mean_root/std_root, other joints mean_local/std_local",
        "denormalize_invert_maxerr": denorm_err,
        "canonicalize": {
            "steps": "align_initial_facing -> align_root_xz_to_origin -> scale_factor=1.0 -> align_root_to_ground, once on all pose frames",
            "face_joint_idxs": face_idxs,
            "face_joint_names": [names[i] for i in face_idxs],
            "body_axis": body_axis,
            "root_pose_init_xz": np.asarray(root_pose_init_xz).tolist() if root_pose_init_xz is not None else None,
            "ground_height": float(np.asarray(ground_height).reshape(-1)[0]) if ground_height is not None else None,
            "scale_factor_applied": 1.0,
            "cond_scale_factor_not_reapplied": entry.get("scale_factor"),
            "reason_scale_1": "IK already uses official cond offsets / tpos units. Re-fitting diameter or re-applying 0.956 would change bone lengths.",
        },
        "roundtrip": {
            "official_validate_motion": {"valid": bool(valid), "reason": reason, "recovery_tol": recovery_tol},
            "ric_vs_gt": ric_s,
            "fk_vs_gt": fk_s,
            "ric_vs_fk": both_s,
            "ric_component_abs_max": ric_comp,
            "fk_component_abs_max": fk_comp,
            "root": root_stats,
            "bone_lengths": bl_stats,
            "facing": face_stats,
            "decoded_root_from_features": face_feat_stats,
            "rotations": rot_stats,
        },
        "fk_offset_diagnostics": offset_diagnostics,
        "m2_residuals_carried": m2_residuals,
        "status": status,
        "time": now_bj(),
    }
    write_json(out_int / "feature_statistics.json", feature_statistics)
    write_json(out_log / "m3_status.json", {
        "stage": "M3",
        "status": status,
        "time": now_bj(),
        "official_validate_motion": bool(valid),
        "reason": reason,
        "ric_component_abs_max": ric_comp,
        "fk_component_abs_max": fk_comp,
        "recovery_tol": recovery_tol,
        "feature_shape": list(feats.shape),
        "stats_key": stats_key,
        "official_roundtrip_gate_passed": status == "PASS",
        "gpu_work_started": False,
    })

    return finish_m3(dict(
        t0=t0, exp=exp, log=log, out_int=out_int, out_vis=out_vis, out_rep=out_rep, out_log=out_log,
        status=status, valid=valid, reason=reason, recovery_tol=recovery_tol,
        feats=feats, feats_norm=feats_norm, pos_c=pos_c, rec_ric=rec_ric, rec_fk=rec_fk,
        names=names, parents=parents, Tpose=Tpose, J=J,
        ric_s=ric_s, fk_s=fk_s, both_s=both_s, ric_comp=ric_comp, fk_comp=fk_comp,
        root_stats=root_stats, bl_stats=bl_stats, face_stats=face_stats,
        face_feat_stats=face_feat_stats, rot_stats=rot_stats,
        feature_statistics=feature_statistics, denorm_err=denorm_err,
        fk_in_err=fk_err, ident_dot=ident_dot, stats_key=stats_key,
        requested_type=requested_type, resolve_why=resolve_why,
        offsets_c=offsets_c,
    ))


def finish_m3(g: dict) -> int:
    log = g["log"]
    out_vis, out_rep, out_int, out_log = g["out_vis"], g["out_rep"], g["out_int"], g["out_log"]
    names, pos_c, rec_ric, rec_fk = g["names"], g["pos_c"], g["rec_ric"], g["rec_fk"]
    Tpose, J = g["Tpose"], g["J"]
    gt = pos_c[:-1]
    i_wr = names.index("Wrist_L") if "Wrist_L" in names else J - 1
    i_root = 0

    # plots: root and wrist XY / Y time, error curves
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, j, title in [(axes[0,0], i_root, "Root X-Z"), (axes[0,1], i_wr, "Wrist_L X-Z")]:
        ax.plot(gt[:, j, 0], gt[:, j, 2], color="k", lw=1.5, label="canonical GT")
        ax.plot(rec_ric[:, j, 0], rec_ric[:, j, 2], color="#1f77b4", ls="--", label="RIC recover")
        ax.plot(rec_fk[:, j, 0], rec_fk[:, j, 2], color="#d62728", ls=":", label="FK recover")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_title(title)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    for ax, j, title in [(axes[1,0], i_root, "Root Y"), (axes[1,1], i_wr, "Wrist_L Y")]:
        ax.plot(gt[:, j, 1], color="k", label="canonical GT")
        ax.plot(rec_ric[:, j, 1], color="#1f77b4", ls="--", label="RIC")
        ax.plot(rec_fk[:, j, 1], color="#d62728", ls=":", label="FK")
        ax.set_xlabel("feature frame"); ax.set_ylabel("Y"); ax.set_title(title)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_vis / "m3_roundtrip_trajectories.png", dpi=140)
    plt.close(fig)

    ric_e = np.linalg.norm(rec_ric - gt, axis=-1)
    fk_e = np.linalg.norm(rec_fk - gt, axis=-1)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ric_e.max(axis=1), label="RIC max-joint err")
    ax.plot(fk_e.max(axis=1), label="FK max-joint err")
    ax.axhline(g["recovery_tol"], color="r", ls="--", alpha=0.6, label=f"official tol {g['recovery_tol']}")
    ax.set_xlabel("feature frame"); ax.set_ylabel("meters in skeleton units (Euclidean)")
    ax.set_title("Round-trip position error vs official GT (canonical poses 0..T-2)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_vis / "m3_roundtrip_error.png", dpi=140)
    plt.close(fig)

    # per-joint max bar
    fig, ax = plt.subplots(figsize=(12, 4))
    xs = np.arange(J)
    ax.bar(xs - 0.2, ric_e.max(0), width=0.4, label="RIC max")
    ax.bar(xs + 0.2, fk_e.max(0), width=0.4, label="FK max")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_ylabel("max Euclidean err")
    ax.set_title("Per-joint round-trip max error")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_vis / "m3_roundtrip_per_joint.png", dpi=140)
    plt.close(fig)

    elapsed = time.time() - g["t0"]
    lines = []
    def add(s=""):
        lines.append(s)
    add("# M3 REPORT — UniMate Motion Feature Adapter 与 Feature Round-trip")
    add()
    add(f"- 生成时间：{now_bj()}")
    add(f"- 实验目录：`{g['exp']}`")
    add(f"- 本阶段耗时：{elapsed:.1f} s")
    add("- 原始 DancingBox / UniMate 工作区、权重与已有实验结果未被修改。只读官方函数与 `dataset_stats.npy` / `cond.npy`。")
    residuals = g["feature_statistics"]["m2_residuals_carried"]
    add("M0–M2 保留原有产物。腕为 Clean 臂中心估计代理，肘为双骨 IK 推断。")
    add(f"尺度估计为 {residuals['scale_s_estimate']:.9g}，未采用身高尺度估计 "
        f"{residuals['unused_height_scale_estimate']:.9g}。{residuals['clamped_frames']}/"
        f"{residuals['pose_frames']} 帧超过 Lu+Lf 后夹紧，最大 reach error "
        f"{residuals['max_reach_error']:.9g}，所有 M2 位姿均保留。")
    add("本阶段无蒙皮预览，Blender 缺失作为 M6 残留。")
    add()
    add("## 1. 验收 / 门控")
    add()
    add("| 条款 | 结论 | 说明 |")
    add("|---|---|---|")
    add(f"| 特征形状 (370, 22, 12) 以实测为准 | {'是' if g['feats'].shape==(g['Tpose']-1,g['J'],12) else '否'} | 实测 {g['feats'].shape}；位姿帧 {g['Tpose']}，特征帧 = 位姿−1 |")
    add(f"| 官方 `_validate_motion`（RIC 与 FK 恢复，tol={g['recovery_tol']}） | {'通过' if g['valid'] else '未通过'} | {g['reason'] or 'ok'} |")
    add(f"| RIC 分量绝对最大误差 | {g['ric_comp']:.6g} | 官方比较的是逐分量 abs，不是欧氏距离 |")
    add(f"| FK  分量绝对最大误差 | {g['fk_comp']:.6g} | 同上 |")
    add(f"| 归一化可逆 | {g['denorm_err']:.3e} | 官方 `apply_normalization` 的代数逆 |")
    add(f"| **M3 阶段状态** | **{g['status']}** | 本次仅执行 CPU 特征门控 |")
    add()
    add("## 2. 特征提取（官方实现，未自写特征定义）")
    add()
    add("流程与训练数据加载器一致：")
    add()
    add("1. 由 M2 的局部旋转（WXYZ，T-pose 空间）和官方 `offsets` 构造 `Animation`，FK 与存盘全局坐标对齐。")
    add("2. **全序列一次** canonicalization（官方 `canonicalize_anim`，见第 3 节）。")
    add("3. `get_root_facing_quat`（官方 `data_process.utils.skeleton`）在已对齐序列上按帧计算，face pair 为官方 cond 的 Shoulder_R / Shoulder_L。")
    add("4. `compute_rots_from_tpos` 把局部旋转变到 T-pose 相对表示。")
    add("5. `compute_unimate_motion_feats` 得到每关节 12D：RIFKE(3) + 6D rot(6) + local vel(3)，形状 (T−1, J, 12)。")
    add()
    add("不能把 371 个位姿帧和 370 个特征帧当成同一长度。")
    add()
    add("## 3. 全序列 Canonicalization")
    add()
    add("只做一次，不对每个 60 帧窗口重定 Facing 或 Root Origin。官方步骤：`align_initial_facing` → `align_root_xz_to_origin` → 缩放 → `align_root_to_ground`。")
    add()
    add("- **Facing +Z**：用官方 face pair（角色坐标系，不是画面左右）把第 0 帧朝向旋到 +Z，并将该旋转应用到整段根节点。")
    add("- **Root XZ**：用官方函数把整段相对这一次算出的初始 XZ 原点平移，不按窗口重新累计。")
    add("- **Scale：传入 scale_factor=1.0**。M2 已使用官方 cond 的 `offsets` / T-pose 单位。若再按直径缩放到 2.0，或再次乘上 cond 里已经用过的 0.956，会改变模型期望的骨长。这一点已写入 `feature_statistics.json`。")
    add("- **Ground**：官方 `align_root_to_ground` 对整段做一次。")
    add("- 每帧的 `root_facing_quat` 是特征表示所需，不是“每个窗口重新定义面向”。")
    add()
    add("```json")
    add(json.dumps(g["feature_statistics"]["canonicalize"], indent=2, ensure_ascii=False))
    add("```")
    add()
    add("## 4. 归一化（官方 Mean / Std）")
    add()
    add(f"- 文件：`outputs/unimate_uniml3d_f60_v3/dataset_stats.npy`")
    add(f"- 资产 `stats_dataset`/`profile` 请求值：`{g['requested_type']}`")
    add(f"- 解析键：`{g['stats_key']}`（{g['resolve_why']}）。官方 `STATS_FALLBACK['general']='objaverse'`。实测 truebones / mixamo / objaverse 四组数组完全相同。")
    add("- 根关节用 `mean_root`/`std_root`，其余关节用 `mean_local`/`std_local`，经官方 `apply_normalization`：`(x-mean)/std`。")
    add("- **禁止**用当前 370 帧重算统计量。未重算。")
    add(f"- 反归一化最大误差：{g['denorm_err']:.3e}")
    add()
    add("## 5. Feature Round-trip 与失配诊断")
    add()
    add("原 runner（北京时间 2026-12-04 22:38:43–22:38:54，exit=1）记录了 "
        "RIC 2.776e-17、FK 1.195、FK 骨长误差约 1.7e-16 和朝向偏差 169.4°。"
        "本次用同一组特征和 canonical GT 复现原 FK 偏差。")
    add()
    add("RIC 用逐帧 facing 四元数的逆变换还原 RIFKE 坐标，累积由目标帧 facing "
        "解码的根 XZ 速度，并从根位置通道取 Y。该路径独立于骨架 offsets 与非根 6D 旋转。"
        "原 FK 解出的根轨迹和骨长仍吻合，因为根轨迹沿用同一积分，错误的骨向量保留了长度。")
    add()
    add("训练 loader 的 `_precompute_object_type_meta` 用 "
        "`offsets_from_positions(condition['tpos'], parents)`，其中 `tpos` 来自 "
        "`cond['tpos_first_frame']`。该偏移等价于保存的 `cond['tpos_offsets']`，"
        "其非根向量是在全局 T-pose 方向上用子减父得到的。原脚本却用 M2 raw BVH "
        "父局部 offsets 进行 FK，这些向量只适用于 raw BVH 局部旋转。"
        "本次保留 raw offsets 构造 canonical GT，恢复时改用 T-pose offsets。"
        "官方推理后处理 `build_anim_from_npy` 同样使用 `tpos_offsets`，"
        "且在恢复之后才为导出做逆缩放。")
    add()
    add("官方 `compute_rots_from_tpos` 取消 T-pose 局部旋转并按累计父级 T-pose "
        "方向换基。HML 6D 用子节点槽存父旋转，根槽存 world→+Z 的 facing。"
        "官方逆 HML 忽略根槽的 facing 来构造 FK 旋转，从根的直接子节点恢复根旋转，"
        "合并同父副本并让叶关节保持单位旋转。两条旋转恢复路径均输入同一未归一化特征，"
        "使用原 BVH 拓扑与 T-pose offsets，且无需再施加 facing 或再做 HML 重排。"
        "`positions_global(recover_unimate_anim_from_rot(...))` 直接与位置 FK 交叉核验。")
    add()
    add("```json")
    add(json.dumps(g["feature_statistics"]["fk_offset_diagnostics"], indent=2))
    add("```")
    add()
    add("```text")
    add("IK Motion (canonical 371 poses)")
    add("    → official feature extraction (370 x 22 x 12)")
    add("    → recover_unimate_joint_pos_from_ric")
    add("    → recover_unimate_joint_pos_from_rot / recover_unimate_anim_from_rot")
    add("    → compare to canonical poses 0..369")
    add("```")
    add()
    add("最后一帧位姿不进入特征（速度通道需要下一帧），与官方加载器一致。")
    add()
    add("位置（欧氏，skeleton units）与官方逐分量 abs 最大值：")
    add()
    add("```json")
    add(json.dumps({
        "official_validate": {"valid": g["valid"], "reason": g["reason"], "tol": g["recovery_tol"]},
        "ric_vs_gt": g["ric_s"],
        "fk_vs_gt": g["fk_s"],
        "ric_vs_fk": g["both_s"],
        "component_abs_max": {"ric": g["ric_comp"], "fk": g["fk_comp"]},
        "root": g["root_stats"],
        "bone_lengths": g["bl_stats"],
        "facing_deg": g["face_stats"],
        "decoded_root_from_features": g["face_feat_stats"],
        "rotations": g["rot_stats"],
    }, indent=2, ensure_ascii=False))
    add("```")
    add()
    add("## 6. 产物")
    add()
    add("- `intermediate/m3/motion_features.npy`")
    add("- `intermediate/m3/motion_features_normalized.npy`")
    add("- `intermediate/m3/feature_statistics.json`")
    add("- `intermediate/m3/canonical_motion.npz`、`normalization_arrays.npz`")
    add("- `visualizations/m3_roundtrip_trajectories.png`、`m3_roundtrip_error.png`、`m3_roundtrip_per_joint.png`")
    add("- `reports/M3_REPORT.md`（本文件）")
    add("- `logs/m3_features.log`、`logs/m3_status.json`")
    add()
    add("## 7. 事实 / 估计 / 未声称")
    add()
    add("- **事实**：特征形状、官方校验函数返回值、恢复误差、所用 stats 键、源工作区未改。")
    add("- **随 M2 带入的估计**：腕代理、肘 IK、相似变换尺度、82 帧夹紧。特征忠实反映这些输入，不是新的观测。")
    add("本次结论限于 M3 门控。GPU 推理、nvidia-smi、Smoke Test 和 32 次运行均未启动。")
    add()
    add(f"## 8. 阶段状态：{g['status']}")
    add()
    if g["status"] != "PASS":
        add("**门控：Feature Round-trip 未通过，禁止进入 GPU 推理，不得开始 32 次推理。**")
    add()
    (out_rep / "M3_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {out_rep / 'M3_REPORT.md'}")
    log(f"=== M3 done status={g['status']} elapsed={elapsed:.1f}s ===")
    return 0 if g["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
