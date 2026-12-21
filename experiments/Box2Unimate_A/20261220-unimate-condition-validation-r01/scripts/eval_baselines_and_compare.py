#!/usr/bin/env python3
"""Stage 5: Fair comparison of UniMate ablations (A0-A5) vs deterministic baselines (M5, M6 SLERP, M7 PCHIP).

Reuses exact M5/M6/M7 animations from 20261220-simple-motion-comparison-r01 for the 6 real clips,
and runs the identical M6 (SLERP) & M7 (PCHIP) algorithms on the 8 synthetic digital GT clips
using the exact same sparse keyframes (stride 8 + endpoints: [0, 8, 16, 24, 32, 40, 48, 56, 59]).

Splits every metric into:
- Keyframe frames (observed by sparse methods)
- Non-keyframe frames (held-out intermediate frames — true in-betweening / completion test)
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01")
PRIOR = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
RIG_META = PRIOR / "intermediate/rig52_meta.json"

CHAIN_BY_LIMB = {
    "left_arm": ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"],
    "right_arm": ["RightShoulder", "RightArm", "RightForeArm", "RightHand"],
    "right_leg": ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"],
    "left_leg": ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"],
    "both_arms": [
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    ],
    "root": ["Hips", "Spine", "RightUpLeg", "LeftUpLeg"],
    "root_yaw": ["Hips", "Spine", "RightUpLeg", "LeftUpLeg"],
}
EE_BY_LIMB = {
    "left_arm": ["LeftHand"],
    "right_arm": ["RightHand"],
    "right_leg": ["RightFoot"],
    "left_leg": ["LeftFoot"],
    "both_arms": ["LeftHand", "RightHand"],
    "root": ["LeftHand", "RightHand"],
    "root_yaw": ["LeftHand", "RightHand"],
}


def rot_angle_deg(q1_wxyz, q2_wxyz) -> np.ndarray:
    shape = q1_wxyz.shape[:-1]
    r1 = Rotation.from_quat(np.asarray(q1_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    r2 = Rotation.from_quat(np.asarray(q2_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    return np.degrees((r1.inv() * r2).magnitude()).reshape(shape)


def fk_52(local_wxyz, root_pos, offsets, parents):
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
    return gpos


def interp_slerp(local_wxyz, root_pos, anchors):
    """M6_Linear: per-joint shortest-path SLERP + linear root translation."""
    T, J = local_wxyz.shape[:2]
    a = np.asarray(sorted(set(anchors)), dtype=int)
    t_eval = np.clip(np.arange(T), a[0], a[-1])
    out_q = np.empty_like(local_wxyz)
    for j in range(J):
        q_xyzw = local_wxyz[a, j][:, [1, 2, 3, 0]].copy()
        for i in range(1, len(q_xyzw)):
            if np.dot(q_xyzw[i], q_xyzw[i - 1]) < 0:
                q_xyzw[i] = -q_xyzw[i]
        sl = Slerp(a, Rotation.from_quat(q_xyzw))
        r = sl(t_eval).as_quat()
        out_q[:, j] = r[:, [3, 0, 1, 2]]
    out_r = np.column_stack([np.interp(t_eval, a, root_pos[a, c]) for c in range(3)])
    return out_q, out_r


def interp_pchip(local_wxyz, root_pos, anchors):
    """M7_Smooth: per-joint unwrapped rotvec PCHIP + root PCHIP."""
    T, J = local_wxyz.shape[:2]
    a = np.asarray(sorted(set(anchors)), dtype=int)
    t_eval = np.clip(np.arange(T), a[0], a[-1])
    out_q = np.empty_like(local_wxyz)
    for j in range(J):
        q_xyzw = local_wxyz[a, j][:, [1, 2, 3, 0]].copy()
        for i in range(1, len(q_xyzw)):
            if np.dot(q_xyzw[i], q_xyzw[i - 1]) < 0:
                q_xyzw[i] = -q_xyzw[i]
        rv = Rotation.from_quat(q_xyzw).as_rotvec()
        rv_i = np.column_stack([PchipInterpolator(a, rv[:, c])(t_eval) for c in range(3)])
        r = Rotation.from_rotvec(rv_i).as_quat()
        out_q[:, j] = r[:, [3, 0, 1, 2]]
    out_r = np.column_stack([PchipInterpolator(a, root_pos[a, c])(t_eval) for c in range(3)])
    return out_q, out_r


def eval_pose_metrics(pos, lrot, ref_pos, ref_lrot, parents, bone_lens, root_idx, chain_idxs, ee_idxs, kf_frames, is_idle):
    T = min(len(pos), len(ref_pos))
    pos, lrot = pos[:T], lrot[:T]
    ref_pos, ref_lrot = ref_pos[:T], ref_lrot[:T]

    fk_rel = pos - pos[:, root_idx:root_idx + 1]
    ref_rel = ref_pos - ref_pos[:, root_idx:root_idx + 1]
    has_child = np.isin(np.arange(52), parents[1:])
    non_chain = [j for j in range(52) if j not in set(chain_idxs) and j != root_idx]

    kf_mask = np.zeros(T, dtype=bool)
    for k in kf_frames:
        if 0 <= k < T:
            kf_mask[k] = True
    nkf_mask = ~kf_mask

    def rms(a, b, sl, js=None):
        if not np.any(sl):
            return None
        da = a[sl] if js is None else a[sl][:, js]
        db = b[sl] if js is None else b[sl][:, js]
        return round(float(np.sqrt(np.mean(np.sum((da - db) ** 2, axis=-1)))), 6)

    def rdeg(sl, js=None):
        if not np.any(sl):
            return None
        jlist = np.where(has_child)[0] if js is None else [j for j in js if has_child[j]]
        if not len(jlist):
            return None
        e = rot_angle_deg(lrot[sl][:, jlist], ref_lrot[sl][:, jlist])
        return round(float(e.mean()), 4), round(float(e.max()), 4)

    all_sl = np.ones(T, dtype=bool)
    rot_all = rdeg(all_sl)
    rot_ch = rdeg(all_sl, chain_idxs)
    rot_kf = rdeg(kf_mask, chain_idxs)
    rot_nkf = rdeg(nkf_mask, chain_idxs)

    jerk = np.diff(fk_rel, n=3, axis=0) * (30.0 ** 3)
    jerk_p95 = round(float(np.percentile(np.linalg.norm(jerk, axis=-1), 95)), 2)
    bone_err = round(float(np.max(np.abs(np.linalg.norm(pos[:, 1:] - pos[:, parents[1:]], axis=-1) - bone_lens))), 6)
    root_drift = round(float(np.sqrt(np.mean(np.sum((pos[:, root_idx] - ref_pos[:, root_idx]) ** 2, axis=-1)))), 6)

    return {
        "ric_pos_rms_ee_bu": None,
        "ric_pos_rms_all_bu": None,
        "fk_ee_rel_rms_bu": rms(fk_rel, ref_rel, all_sl, ee_idxs),
        "fk_chain_rel_rms_bu": rms(fk_rel, ref_rel, all_sl, chain_idxs),
        "fk_all_rel_rms_bu": rms(fk_rel, ref_rel, all_sl),
        "fk_all_world_rms_bu": rms(pos, ref_pos, all_sl),
        "ric_fk_gap_all_bu": 0.0,
        "ric_fk_gap_ee_bu": 0.0,
        "rot_all_mean_deg": rot_all[0] if rot_all else None,
        "rot_all_max_deg": rot_all[1] if rot_all else None,
        "rot_chain_mean_deg": rot_ch[0] if rot_ch else None,
        "rot_chain_max_deg": rot_ch[1] if rot_ch else None,
        "kf_fk_all_rel_bu": rms(fk_rel, ref_rel, kf_mask),
        "nkf_fk_all_rel_bu": rms(fk_rel, ref_rel, nkf_mask),
        "kf_fk_ee_rel_bu": rms(fk_rel, ref_rel, kf_mask, ee_idxs),
        "nkf_fk_ee_rel_bu": rms(fk_rel, ref_rel, nkf_mask, ee_idxs),
        "kf_rot_chain_mean_deg": rot_kf[0] if rot_kf else None,
        "nkf_rot_chain_mean_deg": rot_nkf[0] if rot_nkf else None,
        "inactive_motion_bu": rms(fk_rel, ref_rel, all_sl, non_chain),
        "idle_drift_bu": rms(fk_rel, np.repeat(fk_rel[:1], T, axis=0), all_sl) if is_idle else None,
        "root_drift_bu": root_drift,
        "jerk_p95": jerk_p95,
        "bone_len_max_err_bu": bone_err,
    }


def main():
    z0 = np.load(EXP / "features/encoded/S01_tpose_idle.npz")
    names = [str(x) for x in z0["joint_names"].tolist()]
    parents = np.asarray(z0["parents"], dtype=np.int32)
    offsets = np.asarray(z0["tpos_offsets"], dtype=np.float64)
    root_idx = names.index("mixamorig:Hips")
    bone_lens = np.linalg.norm(offsets[1:], axis=-1)[None, :]

    baselines = {}

    # 1) Synthetic digital GT clips
    syn_m = json.loads((EXP / "inputs/synthetic/manifest.json").read_text(encoding="utf-8"))
    for sid, info in syn_m.items():
        z = np.load(EXP / "features/encoded" / f"{sid}.npz")
        ref_pos = z["gt_global_positions"].astype(np.float64)
        ref_lrot = z["gt_local_rotations"].astype(np.float64)
        limb = info["limb"]
        chain = [names.index(f"mixamorig:{n}") for n in CHAIN_BY_LIMB[limb]]
        ee = [names.index(f"mixamorig:{n}") for n in EE_BY_LIMB[limb]]
        anchors = [0, 8, 16, 24, 32, 40, 48, 56, 59]
        is_idle = "idle" in sid

        q6, r6 = interp_slerp(ref_lrot, ref_pos[:, root_idx], anchors)
        p6 = fk_52(q6, r6, offsets, parents)
        q7, r7 = interp_pchip(ref_lrot, ref_pos[:, root_idx], anchors)
        p7 = fk_52(q7, r7, offsets, parents)

        for tag, pq, rq in (("M6_linear_sparse", p6, q6), ("M7_smooth_sparse", p7, q7)):
            out_dir = EXP / "runs/baselines" / sid / tag
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / "motion.npz",
                global_positions=pq.astype(np.float32),
                local_rotations=rq.astype(np.float32),
                joint_names=np.asarray(names),
                parents=parents,
                tpos_offsets=offsets,
                fps=30,
                kf_frames=np.asarray(anchors, dtype=np.int32),
            )

        baselines[sid] = {
            "dataset": "synthetic_gt",
            "limb": limb,
            "is_idle": is_idle,
            "M5_ref_gt": eval_pose_metrics(ref_pos, ref_lrot, ref_pos, ref_lrot, parents, bone_lens, root_idx, chain, ee, anchors, is_idle),
            "M6_linear_sparse": eval_pose_metrics(p6, q6, ref_pos, ref_lrot, parents, bone_lens, root_idx, chain, ee, anchors, is_idle),
            "M7_smooth_sparse": eval_pose_metrics(p7, q7, ref_pos, ref_lrot, parents, bone_lens, root_idx, chain, ee, anchors, is_idle),
        }

    # 2) Real win60 clips (reuse exact M5, M6, M7 from 20261220-simple-motion-comparison-r01)
    real_m = json.loads((EXP / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))
    for vn, info in real_m.items():
        m5 = np.load(info["M5_win60_motion_npz"])
        m6 = np.load(info["M6_win60_motion_npz"])
        m7 = np.load(info["M7_win60_motion_npz"])
        ref_pos = m5["global_positions"][:60].astype(np.float64)
        ref_lrot = m5["local_rotations"][:60].astype(np.float64)
        limb = info["primary_limb"]
        chain = [names.index(f"mixamorig:{n}") for n in CHAIN_BY_LIMB[limb]]
        ee = [int(x) for x in info["active_end_effectors"]]
        anchors = info["win_anchors_rel"]
        is_idle = "idle" in vn

        baselines[vn] = {
            "dataset": "real_mocap_m5ref",
            "limb": limb,
            "is_idle": is_idle,
            "M5_ref_gt": eval_pose_metrics(ref_pos, ref_lrot, ref_pos, ref_lrot, parents, bone_lens, root_idx, chain, ee, anchors, is_idle),
            "M6_linear_sparse": eval_pose_metrics(m6["global_positions"][:60].astype(np.float64), m6["local_rotations"][:60].astype(np.float64), ref_pos, ref_lrot, parents, bone_lens, root_idx, chain, ee, anchors, is_idle),
            "M7_smooth_sparse": eval_pose_metrics(m7["global_positions"][:60].astype(np.float64), m7["local_rotations"][:60].astype(np.float64), ref_pos, ref_lrot, parents, bone_lens, root_idx, chain, ee, anchors, is_idle),
        }

    (EXP / "metrics/baselines_m5_m6_m7.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    print(f"[Baselines] Saved metrics/baselines_m5_m6_m7.json ({len(baselines)} clips)")

    # Merge with ablations if present
    abl_path = EXP / "metrics/ablations_all.json"
    if not abl_path.exists():
        print("[Compare] ablations_all.json not found yet; skipping merge.")
        return
    abl = json.loads(abl_path.read_text(encoding="utf-8"))

    # Write flat CSV
    cols = [
        "clip", "dataset", "limb", "method", "density", "seed",
        "ric_pos_rms_ee_bu", "fk_ee_rel_rms_bu", "fk_chain_rel_rms_bu", "fk_all_rel_rms_bu",
        "fk_all_world_rms_bu", "ric_fk_gap_all_bu", "ric_fk_gap_ee_bu",
        "rot_all_mean_deg", "rot_chain_mean_deg", "rot_chain_max_deg",
        "kf_fk_all_rel_bu", "nkf_fk_all_rel_bu", "kf_fk_ee_rel_bu", "nkf_fk_ee_rel_bu",
        "kf_rot_chain_mean_deg", "nkf_rot_chain_mean_deg",
        "inactive_motion_bu", "idle_drift_bu", "root_drift_bu", "jerk_p95", "bone_len_max_err_bu",
    ]
    rows = []
    for cid, cdata in abl.items():
        ds = cdata["dataset"]
        limb = cdata["limb"]
        for rkey, rm in cdata["runs"].items():
            ab, dens, seed_s = rkey.split("_")
            row = {"clip": cid, "dataset": ds, "limb": limb, "method": ab, "density": dens, "seed": int(seed_s[1:])}
            for col in cols[6:]:
                row[col] = rm.get(col)
            rows.append(row)
        if cid in baselines:
            for btag, bm in baselines[cid].items():
                if not isinstance(bm, dict):
                    continue
                row = {"clip": cid, "dataset": ds, "limb": limb, "method": btag, "density": "sparse" if "sparse" in btag else "ref", "seed": 0}
                for col in cols[6:]:
                    row[col] = bm.get(col)
                rows.append(row)

    csv_path = EXP / "metrics/summary_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # Aggregate by (dataset, method, density)
    agg = {}
    metric_keys = [
        "ric_pos_rms_ee_bu", "fk_ee_rel_rms_bu", "fk_chain_rel_rms_bu", "fk_all_rel_rms_bu",
        "ric_fk_gap_all_bu", "ric_fk_gap_ee_bu", "rot_chain_mean_deg", "rot_all_mean_deg",
        "kf_fk_all_rel_bu", "nkf_fk_all_rel_bu", "kf_fk_ee_rel_bu", "nkf_fk_ee_rel_bu",
        "kf_rot_chain_mean_deg", "nkf_rot_chain_mean_deg",
        "inactive_motion_bu", "idle_drift_bu", "root_drift_bu", "jerk_p95", "bone_len_max_err_bu",
    ]
    groups = {}
    for row in rows:
        k = f"{row['dataset']}|{row['method']}|{row['density']}"
        groups.setdefault(k, []).append(row)
    for k, rs in sorted(groups.items()):
        agg[k] = {"n": len(rs)}
        for mk in metric_keys:
            vals = [float(r[mk]) for r in rs if r[mk] is not None]
            if vals:
                agg[k][mk] = {"mean": round(float(np.mean(vals)), 5), "max": round(float(np.max(vals)), 5)}

    (EXP / "metrics/summary_by_method.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

    # Seed variance across s42 vs s43 for each (clip, ablation, density)
    seed_var = {}
    for cid, cdata in abl.items():
        sv = {}
        for ab in ("A0", "A1", "A2", "A3", "A4", "A5"):
            for dens in ("dense", "sparse"):
                k42, k43 = f"{ab}_{dens}_s42", f"{ab}_{dens}_s43"
                if k42 in cdata["runs"] and k43 in cdata["runs"]:
                    p42 = np.load(EXP / "runs/ablations" / cid / k42 / "outputs.npz")["global_positions"]
                    p43 = np.load(EXP / "runs/ablations" / cid / k43 / "outputs.npz")["global_positions"]
                    p42r = p42 - p42[:, root_idx:root_idx + 1]
                    p43r = p43 - p43[:, root_idx:root_idx + 1]
                    sv[f"{ab}_{dens}"] = round(float(np.sqrt(np.mean(np.sum((p42r - p43r) ** 2, axis=-1)))), 6)
        seed_var[cid] = sv
    (EXP / "metrics/seed_variance.json").write_text(json.dumps(seed_var, indent=2), encoding="utf-8")
    print(f"[Compare] Wrote {csv_path}, summary_by_method.json, seed_variance.json ({len(rows)} rows)")

    # Print crisp console summary
    print("\n=== AGGREGATE SUMMARY (mean) ===")
    print(f"{'Group':42s} {'fk_ee':>7s} {'fk_all':>7s} {'gap':>7s} {'rot_ch':>7s} {'kf_all':>7s} {'nkf_all':>7s} {'inact':>7s} {'idle':>7s} {'jerk95':>8s}")
    for k, v in sorted(agg.items()):
        def g(mk):
            return f"{v[mk]['mean']:.4f}" if mk in v else "  -   "
        def g1(mk):
            return f"{v[mk]['mean']:.1f}" if mk in v else "  -   "
        print(f"{k:42s} {g('fk_ee_rel_rms_bu'):>7s} {g('fk_all_rel_rms_bu'):>7s} {g('ric_fk_gap_all_bu'):>7s} {g('rot_chain_mean_deg'):>7s} {g('kf_fk_all_rel_bu'):>7s} {g('nkf_fk_all_rel_bu'):>7s} {g('inactive_motion_bu'):>7s} {g('idle_drift_bu'):>7s} {g1('jerk_p95'):>8s}")


if __name__ == "__main__":
    main()
