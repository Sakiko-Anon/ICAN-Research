#!/usr/bin/env python3
"""Generate publication-quality diagnostic plots for 20261220-unimate-condition-validation-r01."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01")
PRIOR = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
PLOTS = EXP / "comparisons/plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def joint_angle_deg(lrot_wxyz, j_idx):
    # Angle away from rest pose identity quaternion
    r = Rotation.from_quat(lrot_wxyz[:, j_idx, [1, 2, 3, 0]])
    return np.degrees(r.magnitude())


def main():
    agg = json.loads((EXP / "metrics/summary_by_method.json").read_text(encoding="utf-8"))
    abl = json.loads((EXP / "metrics/ablations_all.json").read_text(encoding="utf-8"))
    base = json.loads((EXP / "metrics/baselines_m5_m6_m7.json").read_text(encoding="utf-8"))
    z0 = np.load(EXP / "features/encoded/S01_tpose_idle.npz")
    names = [str(x) for x in z0["joint_names"].tolist()]
    root_idx = names.index("mixamorig:Hips")

    # ------------------------------------------------------------
    # Plot 1: A0-A5 Dense Ablation — FK RMS (ee & all) + RIC-FK Gap
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    ab_order = ["A0", "A1", "A2", "A3", "A4", "A5"]
    x = np.arange(len(ab_order))
    w = 0.26
    for ax, ds, title in zip(
        axes,
        ["synthetic_gt", "real_mocap_m5ref"],
        ["Synthetic Digital GT (S01-S08, vs exact GT)", "Real Win60 Clips (6 videos, vs M5 IK proxy)"],
    ):
        fk_ee = [agg.get(f"{ds}|{a}|dense", {}).get("fk_ee_rel_rms_bu", {}).get("mean", 0.0) for a in ab_order]
        fk_all = [agg.get(f"{ds}|{a}|dense", {}).get("fk_all_rel_rms_bu", {}).get("mean", 0.0) for a in ab_order]
        gap = [agg.get(f"{ds}|{a}|dense", {}).get("ric_fk_gap_all_bu", {}).get("mean", 0.0) for a in ab_order]
        b1 = ax.bar(x - w, fk_ee, w, label="FK EE RMS (root-rel)", color="#2b6cb0")
        b2 = ax.bar(x, fk_all, w, label="FK All-52 RMS (root-rel)", color="#dd6b20")
        b3 = ax.bar(x + w, gap, w, label="RIC-FK Gap (All-52)", color="#718096")
        ax.axhline(0.05, color="#c53030", linestyle="--", linewidth=1.2, label="Target 0.05 BU")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if h >= 0.005:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(ab_order)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Error (BU)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Dense Single-Window (win60) Ablation: Position vs HML-Rotation Constraints", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS / "ablation_dense_fk_and_gap.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------
    # Plot 2: Sparse Keyframe Fairness — KF vs Non-KF (A0..A5 vs M6 SLERP vs M7 PCHIP)
    # ------------------------------------------------------------
    methods_sp = [
        ("A0", "sparse", "A0\n(EE pos)"),
        ("A1", "sparse", "A1\n(Ch pos)"),
        ("A2", "sparse", "A2\n(Ch rot)"),
        ("A3", "sparse", "A3\n(Ch p+r)"),
        ("A4", "sparse", "A4\n(A3+vel)"),
        ("A5", "sparse", "A5\n(Full pose)"),
        ("M6_linear_sparse", "sparse", "M6\nSLERP"),
        ("M7_smooth_sparse", "sparse", "M7\nPCHIP"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0), sharey=True)
    xm = np.arange(len(methods_sp))
    wm = 0.36
    for ax, ds, title in zip(
        axes,
        ["synthetic_gt", "real_mocap_m5ref"],
        ["Synthetic Digital GT (vs exact GT)", "Real Win60 Clips (vs M5 IK proxy)"],
    ):
        kf = [agg.get(f"{ds}|{m}|{d}", {}).get("kf_fk_all_rel_bu", {}).get("mean", 0.0) for m, d, _ in methods_sp]
        nkf = [agg.get(f"{ds}|{m}|{d}", {}).get("nkf_fk_all_rel_bu", {}).get("mean", 0.0) for m, d, _ in methods_sp]
        b1 = ax.bar(xm - wm / 2, kf, wm, label="Keyframe FK RMS (observed)", color="#38a169")
        b2 = ax.bar(xm + wm / 2, nkf, wm, label="Non-Keyframe FK RMS (held-out)", color="#e53e3e")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(xm)
        ax.set_xticklabels([lbl for _, _, lbl in methods_sp], fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("All-52 Root-Rel FK RMS (BU)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Sparse Keyframe Fairness: Observed Keyframes vs Held-Out Intermediate Frames", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS / "sparse_kf_vs_nonkf_fairness.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------
    # Plot 3: Idle Drift & Inactive Limb Motion (Dense, s42+s43 mean)
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    idle_vals_syn = [agg.get(f"synthetic_gt|{a}|dense", {}).get("idle_drift_bu", {}).get("mean", 0.0) for a in ab_order]
    idle_vals_real = [agg.get(f"real_mocap_m5ref|{a}|dense", {}).get("idle_drift_bu", {}).get("mean", 0.0) for a in ab_order]
    axes[0].bar(x - 0.18, idle_vals_syn, 0.35, label="Synthetic (S01, S02)", color="#2b6cb0")
    axes[0].bar(x + 0.18, idle_vals_real, 0.35, label="Real (standing-idle)", color="#dd6b20")
    axes[0].set_xticks(x); axes[0].set_xticklabels(ab_order)
    axes[0].set_ylabel("Idle Drift RMS (BU)")
    axes[0].set_title("Dense Idle Drift (Deviation from Frame 0)")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

    inact_syn = [agg.get(f"synthetic_gt|{a}|dense", {}).get("inactive_motion_bu", {}).get("mean", 0.0) for a in ab_order]
    inact_real = [agg.get(f"real_mocap_m5ref|{a}|dense", {}).get("inactive_motion_bu", {}).get("mean", 0.0) for a in ab_order]
    axes[1].bar(x - 0.18, inact_syn, 0.35, label="Synthetic (S01-S08)", color="#2b6cb0")
    axes[1].bar(x + 0.18, inact_real, 0.35, label="Real (6 videos)", color="#dd6b20")
    axes[1].set_xticks(x); axes[1].set_xticklabels(ab_order)
    axes[1].set_ylabel("Inactive Limb RMS (BU)")
    axes[1].set_title("Dense Inactive-Limb Unwanted Motion")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.suptitle("Controlling Idle Drift & Unwanted Non-Target Limb Motion (Dense win60)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS / "idle_drift_and_inactive_motion.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------
    # Plot 4: Trajectory & Joint-Angle Curves for 4 Representative Clips (Dense & Sparse)
    # ------------------------------------------------------------
    showcase = [
        ("S03_left_arm_raise", "mixamorig:LeftArm", "synthetic_gt"),
        ("S06_right_leg_knee", "mixamorig:RightUpLeg", "synthetic_gt"),
        ("standing-lifting_arm", "mixamorig:LeftArm", "real_mocap_m5ref"),
        ("tpose-arms", "mixamorig:RightArm", "real_mocap_m5ref"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    t = np.arange(60) / 30.0
    for ax, (cid, jname, ds) in zip(axes.ravel(), showcase):
        ji = names.index(jname)
        if ds == "synthetic_gt":
            z = np.load(EXP / "features/encoded" / f"{cid}.npz")
            ref_q = z["gt_local_rotations"]
            m7_q = np.load(EXP / "runs/baselines" / cid / "M7_smooth_sparse/motion.npz")["local_rotations"]
            ref_label = "Digital GT"
        else:
            ref_m = json.loads((EXP / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))[cid]
            ref_q = np.load(ref_m["M5_win60_motion_npz"])["local_rotations"][:60]
            m7_q = np.load(ref_m["M7_win60_motion_npz"])["local_rotations"][:60]
            ref_label = "M5 Direct IK"

        ax.plot(t, joint_angle_deg(ref_q, ji), "k-", linewidth=2.2, label=ref_label)
        for tag, lbl, col, ls in [
            ("A0_dense_s42", "A0 Dense s42", "#e53e3e", "--"),
            ("A2_dense_s42", "A2 Dense s42 (rot)", "#805ad5", "-."),
            ("A3_dense_s42", "A3 Dense s42 (p+r)", "#3182ce", "-"),
            ("A5_sparse_s42", "A5 Sparse s42", "#d69e2e", ":"),
        ]:
            p = EXP / "runs/ablations" / cid / tag / "outputs.npz"
            if p.exists():
                q = np.load(p)["local_rotations"]
                ax.plot(t, joint_angle_deg(q, ji), linestyle=ls, color=col, linewidth=1.6, label=lbl)
        ax.plot(t, joint_angle_deg(m7_q, ji), color="#38a169", linewidth=1.3, linestyle="--", alpha=0.85, label="M7 PCHIP Sparse")
        ax.set_title(f"{cid} — {jname.split(':')[1]} rotation magnitude", fontsize=10)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Angle from rest (deg)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Joint Angle Trajectories: Historical A0 vs Repaired HML-Rotation Masks vs M7 PCHIP", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PLOTS / "angle_curves_comparison.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------
    # Plot 5: Sparse In-Betweening Error Profile Across Frame Index (S03_left_arm_raise)
    # ------------------------------------------------------------
    cid = "S03_left_arm_raise"
    z = np.load(EXP / "features/encoded" / f"{cid}.npz")
    gt_p = z["gt_global_positions"]
    gt_r = gt_p - gt_p[:, root_idx:root_idx + 1]
    anchors = [0, 8, 16, 24, 32, 40, 48, 56, 59]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for label, p, col, ls in [
        ("Official U2 inbetween s42 (B,1,1,T)", EXP / "runs/U2_official/S03_left_arm_raise/official_inbetween_stride8/s42/outputs.npz", "#c53030", "-"),
        ("A5 Sparse s42 (full pose on kf)", EXP / "runs/ablations/S03_left_arm_raise/A5_sparse_s42/outputs.npz", "#d69e2e", "-"),
        ("A3 Sparse s42 (chain p+r on kf)", EXP / "runs/ablations/S03_left_arm_raise/A3_sparse_s42/outputs.npz", "#3182ce", "--"),
        ("M6 SLERP Sparse", EXP / "runs/baselines/S03_left_arm_raise/M6_linear_sparse/motion.npz", "#805ad5", "-."),
        ("M7 PCHIP Sparse", EXP / "runs/baselines/S03_left_arm_raise/M7_smooth_sparse/motion.npz", "#38a169", "-"),
    ]:
        if p.exists():
            arr = np.load(p)["global_positions"]
            ar = arr - arr[:, root_idx:root_idx + 1]
            err_t = np.sqrt(np.mean(np.sum((ar - gt_r) ** 2, axis=-1), axis=-1))
            ax.plot(np.arange(60), err_t, linestyle=ls, color=col, linewidth=1.8, label=label)
    for a in anchors:
        ax.axvline(a, color="gray", alpha=0.25, linestyle=":")
    ax.set_xlabel("Frame index (30 FPS; vertical dotted lines = observed keyframes)")
    ax.set_ylabel("All-52 Root-Rel FK RMS Error (BU)")
    ax.set_title("Per-Frame Error Profile on S03_left_arm_raise: Keyframes vs Intermediate In-Betweening")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS / "s03_sparse_per_frame_error.png", dpi=160)
    plt.close(fig)

    print(f"[Plots] Generated 5 diagnostic plots in {PLOTS}")


if __name__ == "__main__":
    main()
