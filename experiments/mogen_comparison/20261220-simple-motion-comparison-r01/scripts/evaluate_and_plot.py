#!/usr/bin/env python3
"""Comprehensive quantitative evaluation and plotting for 20261220-simple-motion-comparison-r01.

IMPORTANT: There is NO independent 3D ground truth. Metrics against M5 (split-limb IK proxy)
are explicitly labeled as proxy consistency, NEVER as ground-truth accuracy.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
CFG = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))

# Unified method list for full-length & win60 comparison (both seeds recorded for generative!)
FULL_METHODS = [
    ("M1_s42", "M1_dancingbox_full_s42", "M1 DancingBox s42", "#e41a1c"),
    ("M1_s43", "M1_dancingbox_full_s43", "M1 DancingBox s43", "#fb8072"),
    ("M2_s42", "M2_unimate_dense_full_s42", "M2 UniMate Dense s42", "#377eb8"),
    ("M2_s43", "M2_unimate_dense_full_s43", "M2 UniMate Dense s43", "#80b1d3"),
    ("M3_s42", "M3_unimate_sparse_full_s42", "M3 UniMate Sparse s42", "#984ea3"),
    ("M3_s43", "M3_unimate_sparse_full_s43", "M3 UniMate Sparse s43", "#bebada"),
    ("M4_mav2", "M4_mocapanything_v2", "M4 MoCapAnything V2", "#ff7f00"),
    ("M5_ik", "M5_direct_ik", "M5 Direct IK", "#4daf4a"),
    ("M6_lin", "M6_linear", "M6 Linear (SLERP)", "#a65628"),
    ("M7_smt", "M7_smooth", "M7 Smooth (PCHIP)", "#17becf"),
]

WIN60_METHODS = [
    ("M1_s42", "M1_dancingbox_win60_s42", "M1 DancingBox s42", "#e41a1c"),
    ("M1_s43", "M1_dancingbox_win60_s43", "M1 DancingBox s43", "#fb8072"),
    ("M2_s42", "M2_unimate_dense_win60_s42", "M2 UniMate Dense s42", "#377eb8"),
    ("M2_s43", "M2_unimate_dense_win60_s43", "M2 UniMate Dense s43", "#80b1d3"),
    ("M3_s42", "M3_unimate_sparse_win60_s42", "M3 UniMate Sparse s42", "#984ea3"),
    ("M3_s43", "M3_unimate_sparse_win60_s43", "M3 UniMate Sparse s43", "#bebada"),
    ("M4_mav2", "M4_mocapanything_v2_win60", "M4 MoCapAnything V2", "#ff7f00"),
    ("M5_ik", "M5_direct_ik_win60", "M5 Direct IK", "#4daf4a"),
    ("M6_lin", "M6_linear_win60", "M6 Linear (SLERP)", "#a65628"),
    ("M7_smt", "M7_smooth_win60", "M7 Smooth (PCHIP)", "#17becf"),
]


def angle_from_down_deg(vec):
    """Angle in degrees from vertical down [0, -1, 0]; 0=hanging down, 90=horizontal, 180=straight up."""
    n = np.maximum(np.linalg.norm(vec, axis=-1), 1e-12)
    cos = np.clip(-vec[..., 1] / n, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def joint_flex_deg(prox_vec, dist_vec):
    """Bend angle in degrees: 0=straight limb, 90=right-angle bent elbow/knee."""
    pn = np.maximum(np.linalg.norm(prox_vec, axis=-1), 1e-12)
    dn = np.maximum(np.linalg.norm(dist_vec, axis=-1), 1e-12)
    cos = np.clip(np.sum(prox_vec * dist_vec, axis=-1) / (pn * dn), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def extract_angles(pos, names):
    j = lambda n: names.index(f"mixamorig:{n}")
    out = {
        "L_arm_elev": angle_from_down_deg(pos[:, j("LeftForeArm")] - pos[:, j("LeftArm")]),
        "L_elbow_bend": joint_flex_deg(pos[:, j("LeftForeArm")] - pos[:, j("LeftArm")],
                                       pos[:, j("LeftHand")] - pos[:, j("LeftForeArm")]),
        "R_arm_elev": angle_from_down_deg(pos[:, j("RightForeArm")] - pos[:, j("RightArm")]),
        "R_elbow_bend": joint_flex_deg(pos[:, j("RightForeArm")] - pos[:, j("RightArm")],
                                       pos[:, j("RightHand")] - pos[:, j("RightForeArm")]),
        "R_hip_elev": angle_from_down_deg(pos[:, j("RightLeg")] - pos[:, j("RightUpLeg")]),
        "R_knee_bend": joint_flex_deg(pos[:, j("RightLeg")] - pos[:, j("RightUpLeg")],
                                      pos[:, j("RightFoot")] - pos[:, j("RightLeg")]),
        "L_hip_elev": angle_from_down_deg(pos[:, j("LeftLeg")] - pos[:, j("LeftUpLeg")]),
        "L_knee_bend": joint_flex_deg(pos[:, j("LeftLeg")] - pos[:, j("LeftUpLeg")],
                                      pos[:, j("LeftFoot")] - pos[:, j("LeftLeg")]),
    }
    return out


def compute_metrics(pos, names, parents, offsets, primary_limb, fps=30.0, ref_pos=None):
    T = len(pos)
    ang = extract_angles(pos, names)
    j = lambda n: names.index(f"mixamorig:{n}")
    hips = pos[:, j("Hips")]
    # Root-relative positions for fair motion comparison
    rel = pos - hips[:, None, :]

    # Bone length preservation error
    rest_len = np.linalg.norm(offsets[1:], axis=-1)
    actual_len = np.linalg.norm(pos[:, 1:] - pos[:, parents[1:]], axis=-1)
    bone_err_max = float(np.max(np.abs(actual_len - rest_len)))

    # Velocity / Jerk (on 18 core body joints excluding fingers)
    core_names = ["Hips","Spine","Spine1","Spine2","Neck","Head",
                  "LeftArm","LeftForeArm","LeftHand","RightArm","RightForeArm","RightHand",
                  "LeftUpLeg","LeftLeg","LeftFoot","RightUpLeg","RightLeg","RightFoot"]
    core_idx = [j(n) for n in core_names]
    core = pos[:, core_idx]
    vel = np.diff(core, axis=0) * fps
    vel_mag = np.linalg.norm(vel, axis=-1)
    acc = np.diff(vel, axis=0) * fps if len(vel) >= 2 else np.zeros((1, len(core_idx), 3))
    jerk = np.diff(acc, axis=0) * fps if len(acc) >= 2 else np.zeros((1, len(core_idx), 3))
    jerk_mag = np.linalg.norm(jerk, axis=-1)
    step_max = float(np.linalg.norm(np.diff(core, axis=0), axis=-1).max()) if T >= 2 else 0.0

    # Active vs inactive limb displacement (relative to frame 0 in root-relative coords!)
    limbs = {
        "L_arm": [j("LeftForeArm"), j("LeftHand")],
        "R_arm": [j("RightForeArm"), j("RightHand")],
        "L_leg": [j("LeftLeg"), j("LeftFoot")],
        "R_leg": [j("RightLeg"), j("RightFoot")],
    }
    disp = {k: float(np.linalg.norm(rel[:, idxs] - rel[0:1, idxs], axis=-1).max()) for k, idxs in limbs.items()}
    if primary_limb == "left_arm":
        active_keys, inactive_keys = ["L_arm"], ["R_arm", "L_leg", "R_leg"]
    elif primary_limb == "right_leg":
        active_keys, inactive_keys = ["R_leg"], ["L_arm", "R_arm", "L_leg"]
    else:
        active_keys, inactive_keys = ["L_arm", "R_arm"], ["L_leg", "R_leg"]

    inactive_max = max(disp[k] for k in inactive_keys)
    active_max = max(disp[k] for k in active_keys)
    root_drift_max = float(np.linalg.norm(hips - hips[0:1], axis=-1).max())

    # Feet horizontal slide proxy (lowest foot Y variation / XZ speed)
    lf, rf = pos[:, j("LeftFoot")], pos[:, j("RightFoot")]
    foot_xz_speed = max(
        float(np.linalg.norm(np.diff(lf[:, [0, 2]], axis=0), axis=-1).mean() * fps) if T >= 2 else 0.0,
        float(np.linalg.norm(np.diff(rf[:, [0, 2]], axis=0), axis=-1).mean() * fps) if T >= 2 else 0.0,
    )

    m = {
        "frames": int(T),
        "hips0_y": round(float(hips[0, 1]), 4),
        "root_drift_max": round(root_drift_max, 4),
        "bone_len_err_max": round(bone_err_max, 6),
        "step_max": round(step_max, 4),
        "vel_p95": round(float(np.percentile(vel_mag, 95)), 3),
        "jerk_p95": round(float(np.percentile(jerk_mag, 95)), 2),
        "active_max_disp": round(active_max, 4),
        "inactive_max_disp": round(inactive_max, 4),
        "foot_xz_speed_mean": round(foot_xz_speed, 4),
        "L_arm_elev_0": round(float(ang["L_arm_elev"][0]), 1),
        "L_arm_elev_end": round(float(ang["L_arm_elev"][-1]), 1),
        "L_arm_elev_range": round(float(ang["L_arm_elev"].max() - ang["L_arm_elev"].min()), 1),
        "L_elbow_0": round(float(ang["L_elbow_bend"][0]), 1),
        "L_elbow_max": round(float(ang["L_elbow_bend"].max()), 1),
        "R_arm_elev_0": round(float(ang["R_arm_elev"][0]), 1),
        "R_arm_elev_end": round(float(ang["R_arm_elev"][-1]), 1),
        "R_arm_elev_range": round(float(ang["R_arm_elev"].max() - ang["R_arm_elev"].min()), 1),
        "R_hip_0": round(float(ang["R_hip_elev"][0]), 1),
        "R_hip_max": round(float(ang["R_hip_elev"].max()), 1),
        "R_knee_0": round(float(ang["R_knee_bend"][0]), 1),
        "R_knee_max": round(float(ang["R_knee_bend"].max()), 1),
        "disp_L_arm": round(disp["L_arm"], 4),
        "disp_R_arm": round(disp["R_arm"], 4),
        "disp_L_leg": round(disp["L_leg"], 4),
        "disp_R_leg": round(disp["R_leg"], 4),
    }

    # Consistency vs M5 proxy (explicitly NOT ground truth!)
    if ref_pos is not None:
        ref_rel = ref_pos - ref_pos[:, j("Hips"):j("Hips")+1, :]
        ee_name = "RightFoot" if primary_limb == "right_leg" else "LeftHand"
        ee_idx = [j(ee_name)]
        if primary_limb == "both_arms":
            ee_idx.append(j("RightHand"))
        ee_rms = float(np.sqrt(np.mean(np.sum((rel[:, ee_idx] - ref_rel[:, ee_idx]) ** 2, axis=-1))))
        m["proxy_ee_rms_vs_M5"] = round(ee_rms, 4)
        # Also Pearson correlation of primary angle curve vs M5
        ref_ang = extract_angles(ref_pos, names)
        pk = "R_hip_elev" if primary_limb == "right_leg" else "L_arm_elev"
        a1, a2 = ang[pk], ref_ang[pk]
        if np.std(a1) > 1e-4 and np.std(a2) > 1e-4:
            m["proxy_angle_corr_vs_M5"] = round(float(np.corrcoef(a1, a2)[0, 1]), 3)
        else:
            m["proxy_angle_corr_vs_M5"] = None
    return m, ang


def main():
    metrics_dir = EXP / "metrics"
    plots_dir = EXP / "comparisons/plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {"full": {}, "win60": {}, "unimate_ric_fk": {}, "mocap_coverage": {}}
    csv_rows = []

    for vn, vcfg in CFG["videos"].items():
        primary = vcfg["primary_limb"]
        wlo, whi = vcfg["unimate_window"]
        # Load MoCap coverage
        mc_p = EXP / "mocap" / vn / "bbox_split/mocap_summary.json"
        if mc_p.exists():
            all_metrics["mocap_coverage"][vn] = json.loads(mc_p.read_text(encoding="utf-8"))

        for scope, mlist in (("full", FULL_METHODS), ("win60", WIN60_METHODS)):
            all_metrics[scope][vn] = {}
            ref_tag = "M5_direct_ik" if scope == "full" else "M5_direct_ik_win60"
            ref_npz = np.load(EXP / "animations" / vn / ref_tag / "motion.npz")
            ref_pos = ref_npz["global_positions"]
            ref_names = ref_npz["joint_names"].tolist()
            anchors = ref_npz["anchor_frames"] if "anchor_frames" in ref_npz else np.array([], dtype=int)

            angles_cache = {}
            traj_cache = {}
            for short_k, folder, label, color in mlist:
                mp = EXP / "animations" / vn / folder / "motion.npz"
                if not mp.exists():
                    continue
                z = np.load(mp)
                pos = z["global_positions"]
                names = z["joint_names"].tolist()
                parents = z["parents"]
                offsets = z["tpos_offsets"]
                m, ang = compute_metrics(pos, names, parents, offsets, primary, ref_pos=ref_pos)
                # Append UniMate seam & RIC/FK info if available
                sp = EXP / "animations" / vn / folder / "status.json"
                if sp.exists():
                    st = json.loads(sp.read_text(encoding="utf-8"))
                    m["ric_rms"] = st.get("ric_channel_rms_vs_input")
                    m["fk_rel_rms"] = st.get("fk_root_rel_rms_vs_input")
                    m["elapsed_s"] = st.get("elapsed_s")
                    m["peak_vram_mib"] = st.get("peak_allocated_mib")
                    seams = st.get("seam_frames", [])
                    m["n_seams"] = len(seams)
                    if seams:
                        ee_i = names.index("mixamorig:RightFoot" if primary == "right_leg" else "mixamorig:LeftHand")
                        jumps = [float(np.linalg.norm(pos[s, ee_i] - pos[s - 1, ee_i])) for s in seams if 0 < s < len(pos)]
                        m["seam_ee_jump_max"] = round(max(jumps), 4) if jumps else 0.0
                    if scope == "full":
                        all_metrics["unimate_ric_fk"][f"{vn}_{short_k}"] = {
                            "ric_rms": m["ric_rms"], "fk_rel_rms": m["fk_rel_rms"], "seam_frames": seams
                        }
                # Append M1 status if available
                if short_k.startswith("M1_"):
                    sd = short_k.split("_")[1]
                    m1p = EXP / "intermediate" / vn / f"dancingbox_m1_{sd}/status.json"
                    if m1p.exists():
                        st = json.loads(m1p.read_text(encoding="utf-8"))
                        m["elapsed_s"] = st.get("elapsed_s")
                        m["peak_vram_mib"] = st.get("peak_allocated_mib")
                all_metrics[scope][vn][short_k] = m
                csv_rows.append({"video": vn, "scope": scope, "method": short_k, **m})
                angles_cache[short_k] = (ang, label, color)
                hips = pos[:, names.index("mixamorig:Hips")]
                ee_i = names.index("mixamorig:RightFoot" if primary == "right_leg" else "mixamorig:LeftHand")
                traj_cache[short_k] = (pos[:, ee_i] - hips, label, color)

            # Plot full-length angles & trajectories
            if scope == "full" and angles_cache:
                t_sec = np.arange(len(ref_pos)) / 30.0
                if primary == "left_arm":
                    panels = [("L_arm_elev", "Left Upper Arm Elevation (deg from down)"),
                              ("L_elbow_bend", "Left Elbow Bend (deg, 0=straight)"),
                              ("R_arm_elev", "Right Arm Elevation (UNWANTED, deg)")]
                elif primary == "right_leg":
                    panels = [("R_hip_elev", "Right Thigh Elevation (deg from down)"),
                              ("R_knee_bend", "Right Knee Bend (deg, 0=straight)"),
                              ("L_arm_elev", "Left Arm Elevation (UNWANTED, deg)")]
                else:
                    panels = [("L_arm_elev", "Left Upper Arm Elevation (deg from down)"),
                              ("R_arm_elev", "Right Upper Arm Elevation (deg from down)"),
                              ("L_elbow_bend", "Left Elbow Bend (deg)")]
                fig, axes = plt.subplots(len(panels), 1, figsize=(12, 9), sharex=True)
                for ax, (pkey, title) in zip(axes, panels):
                    ax.axvspan(wlo / 30.0, whi / 30.0, color="#ffe082", alpha=0.22, label="UniMate win60")
                    for sk, (ang, label, color) in angles_cache.items():
                        # Plot seed 42 solid, seed 43 dashed
                        ls = "--" if sk.endswith("_s43") else "-"
                        lw = 2.0 if sk in ("M5_ik", "M4_mav2", "M6_lin", "M7_smt") else 1.4
                        ax.plot(t_sec[:len(ang[pkey])], ang[pkey], ls=ls, lw=lw, color=color, alpha=0.9, label=label)
                    if len(anchors):
                        ax.scatter(anchors / 30.0, angles_cache["M5_ik"][0][pkey][anchors], s=14, c="black", zorder=5, label="Sparse Keyframes")
                    ax.set_ylabel("deg")
                    ax.set_title(f"{vn} — {title}")
                    ax.grid(True, alpha=0.3)
                axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5)
                axes[-1].set_xlabel("Time (s, 30 FPS)")
                plt.tight_layout()
                fig.savefig(plots_dir / f"{vn}_angles.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

                # Trajectories plot (X/Y/Z root-relative)
                fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
                ee_lbl = "RightFoot" if primary == "right_leg" else "LeftHand"
                for d_i, ax_lbl in enumerate(("X (+Left)", "Y (+Up)", "Z (+Forward)")):
                    ax = axes[d_i]
                    ax.axvspan(wlo / 30.0, whi / 30.0, color="#ffe082", alpha=0.22)
                    for sk, (tr, label, color) in traj_cache.items():
                        ls = "--" if sk.endswith("_s43") else "-"
                        lw = 1.9 if sk in ("M5_ik", "M4_mav2", "M7_smt") else 1.3
                        ax.plot(t_sec[:len(tr)], tr[:, d_i], ls=ls, lw=lw, color=color, alpha=0.9, label=label)
                    ax.set_ylabel(f"{ax_lbl} (BU)")
                    ax.set_title(f"{vn} — {ee_lbl} Root-Relative Trajectory ({ax_lbl})")
                    ax.grid(True, alpha=0.3)
                axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5)
                axes[-1].set_xlabel("Time (s, 30 FPS)")
                plt.tight_layout()
                fig.savefig(plots_dir / f"{vn}_trajectories.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

    # Idle drift bar chart
    if "standing-idle" in all_metrics["full"] and all_metrics["full"]["standing-idle"]:
        idm = all_metrics["full"]["standing-idle"]
        keys = [k for k in idm.keys()]
        vals_act = [max(idm[k]["disp_L_arm"], idm[k]["disp_R_arm"], idm[k]["disp_L_leg"], idm[k]["disp_R_leg"]) for k in keys]
        vals_root = [idm[k]["root_drift_max"] for k in keys]
        fig, ax = plt.subplots(figsize=(11, 4.8))
        x = np.arange(len(keys))
        ax.bar(x - 0.18, vals_act, width=0.35, label="Max Limb Disp (BU, ideal=0)", color="#e41a1c")
        ax.bar(x + 0.18, vals_root, width=0.35, label="Max Root Drift (BU, ideal=0)", color="#377eb8")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=25, ha="right")
        ax.set_ylabel("Max Displacement (BU)")
        ax.set_title("standing-idle: Unwanted Motion Across Methods (Full Length, Lower = Better)")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(plots_dir / "idle_drift_comparison.png", dpi=150)
        plt.close(fig)

    # Summary Dashboard (mean across 6 videos)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    order = [k for k, _, _, _ in FULL_METHODS if any(k in all_metrics["full"][v] for v in CFG["videos"])]
    def avg(field):
        return [float(np.mean([all_metrics["full"][v][k][field] for v in CFG["videos"] if k in all_metrics["full"][v] and all_metrics["full"][v][k].get(field) is not None])) for k in order]
    def avg_non_idle(field):
        return [float(np.mean([all_metrics["full"][v][k][field] for v in CFG["videos"] if v != "standing-idle" and k in all_metrics["full"][v] and all_metrics["full"][v][k].get(field) is not None])) for k in order]

    x = np.arange(len(order))
    axes[0, 0].bar(x, avg("inactive_max_disp"), color="#984ea3")
    axes[0, 0].set_title("Mean Max Inactive-Limb Displacement (BU, lower=better)")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(order, rotation=25, ha="right"); axes[0, 0].grid(True, axis="y", alpha=0.3)

    axes[0, 1].bar(x, avg("jerk_p95"), color="#ff7f00")
    axes[0, 1].set_title("Mean Core-Joint Jerk P95 (BU/s^3, lower=smoother)")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(order, rotation=25, ha="right"); axes[0, 1].grid(True, axis="y", alpha=0.3)

    axes[1, 0].bar(x, avg_non_idle("proxy_ee_rms_vs_M5"), color="#377eb8")
    axes[1, 0].set_title("Mean End-Effector RMS vs M5 Proxy (5 moving videos, NOT GT)")
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(order, rotation=25, ha="right"); axes[1, 0].grid(True, axis="y", alpha=0.3)

    axes[1, 1].bar(x, avg("root_drift_max"), color="#4daf4a")
    axes[1, 1].set_title("Mean Max Root Drift (BU, static base -> lower=better)")
    axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(order, rotation=25, ha="right"); axes[1, 1].grid(True, axis="y", alpha=0.3)

    plt.suptitle("Simple Motion Comparison (6 Videos, X-Bot 52 Joints, Full Length)", fontsize=13)
    plt.tight_layout()
    fig.savefig(plots_dir / "summary_dashboard.png", dpi=150)
    plt.close(fig)

    (metrics_dir / "all_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    if csv_rows:
        keys_all = list(dict.fromkeys(k for r in csv_rows for k in r.keys()))
        with (metrics_dir / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys_all)
            wr.writeheader()
            wr.writerows(csv_rows)
    print(f"Wrote {metrics_dir/'all_metrics.json'}, {metrics_dir/'summary_table.csv'}, and plots in {plots_dir}")


if __name__ == "__main__":
    main()
