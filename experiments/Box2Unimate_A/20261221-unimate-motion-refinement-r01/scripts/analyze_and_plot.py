#!/usr/bin/env python3
"""Generate summary tables & publication-grade diagnostic plots for
20261221-unimate-motion-refinement-r01.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
PLOTS = EXP / "comparisons/plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def mean_or_nan(vals):
    vals = [float(v) for v in vals if v is not None]
    return float(np.mean(vals)) if vals else np.nan


def std_or_zero(vals):
    vals = [float(v) for v in vals if v is not None]
    return float(np.std(vals)) if len(vals) > 1 else 0.0


def main():
    e1_cpu = json.loads((EXP / "metrics/exp1_cpu_baselines.json").read_text(encoding="utf-8"))
    e2_cpu = json.loads((EXP / "metrics/exp2_cpu_baselines.json").read_text(encoding="utf-8"))
    e1_gpu = json.loads((EXP / "metrics/exp1_gpu_unimate.json").read_text(encoding="utf-8")) if (EXP / "metrics/exp1_gpu_unimate.json").exists() else {}
    e2b_gpu = json.loads((EXP / "metrics/exp2_body_gpu.json").read_text(encoding="utf-8")) if (EXP / "metrics/exp2_body_gpu.json").exists() else {}
    e2l_gpu = json.loads((EXP / "metrics/exp2_limb_gpu.json").read_text(encoding="utf-8")) if (EXP / "metrics/exp2_limb_gpu.json").exists() else {}
    e3_dev = json.loads((EXP / "metrics/exp3_dev.json").read_text(encoding="utf-8")) if (EXP / "metrics/exp3_dev.json").exists() else {}
    e3_test = json.loads((EXP / "metrics/exp3_test.json").read_text(encoding="utf-8")) if (EXP / "metrics/exp3_test.json").exists() else {}

    # -------------------------------------------------------------
    # Plot 1: Exp 1 — Keyframe Density (K1=30 -> K5=2)
    # -------------------------------------------------------------
    k_tags = ["K1_30", "K2_15", "K3_9", "K4_4", "K5_2"]
    k_lbls = ["30f\n(K1)", "15f\n(K2)", "9f\n(K3)", "4f\n(K4)", "2f\n(K5)"]
    if e1_gpu:
        exp1_clips = sorted({k.split("|")[0] for k in e1_gpu.keys()})
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=False)
        for ax, metric, ylabel, title in [
            (axes[0], "nkf_fk_all_rel_bu", "Non-KF FK RMS (BU)", "Completion Error vs Keyframe Density"),
            (axes[1], "jerk_p95", "Jerk P95 (BU/s³)", "Smoothness / Sawtooth Jitter (log)"),
            (axes[2], "boundary_jump_bu", "Boundary Jump (BU)", "Keyframe Boundary Jump"),
        ]:
            for lbl, vals, col, mk in [
                ("B1 SLERP", [mean_or_nan([e1_cpu[c]["runs"][f"{kt}|B1_slerp"][metric] for c in exp1_clips]) for kt in k_tags], "#805ad5", "o"),
                ("B2 PCHIP", [mean_or_nan([e1_cpu[c]["runs"][f"{kt}|B2_pchip"][metric] for c in exp1_clips]) for kt in k_tags], "#38a169", "s"),
                ("B4 UniMate Repaired", [mean_or_nan([v[metric] for k, v in e1_gpu.items() if k.split("|")[1] == kt and k.split("|")[2] == "B4_repaired_sparse"]) for kt in k_tags], "#dd6b20", "^"),
                ("B3 UniMate Official (4 clips)", [mean_or_nan([v[metric] for k, v in e1_gpu.items() if k.split("|")[1] == kt and k.split("|")[2] == "B3_official_inbetween"]) for kt in k_tags], "#c53030", "x"),
            ]:
                ax.plot(range(5), vals, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl)
            ax.set_xticks(range(5)); ax.set_xticklabels(k_lbls)
            ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10.5)
            if metric == "jerk_p95":
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5)
        fig.suptitle("Exp 1: Keyframe Density Sweep Across D1 / D2 / D3-dev (8 Core Clips)", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(PLOTS / "exp1_keyframe_density.png", dpi=160)
        plt.close(fig)

    # -------------------------------------------------------------
    # Plot 2: Exp 2 — Continuous Missing Motion (Full-body + Limb)
    # -------------------------------------------------------------
    g_tags = ["G1_10", "G2_20", "G3_30", "G4_45"]
    g_lbls = ["10f\n0.33s", "20f\n0.67s", "30f\n1.00s", "45f\n1.50s"]
    if e2b_gpu:
        b_clips = sorted({k.split("|")[0] for k in e2b_gpu.keys()})
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=False)
        # Full body
        ax = axes[0]
        for lbl, vals, col, mk in [
            ("SLERP", [mean_or_nan([e2_cpu[c]["runs"][f"{gt}|full_body|B1_slerp"]["nkf_fk_all_rel_bu"] for c in b_clips]) for gt in g_tags], "#805ad5", "o"),
            ("PCHIP", [mean_or_nan([e2_cpu[c]["runs"][f"{gt}|full_body|B2_pchip"]["nkf_fk_all_rel_bu"] for c in b_clips]) for gt in g_tags], "#38a169", "s"),
            ("UniMate Native", [mean_or_nan([v["nkf_fk_all_rel_bu"] for k, v in e2b_gpu.items() if k.split("|")[1] == gt]) for gt in g_tags], "#e53e3e", "^"),
        ]:
            ax.plot(range(4), vals, marker=mk, color=col, linewidth=2.0, label=lbl)
        ax.set_xticks(range(4)); ax.set_xticklabels(g_lbls)
        ax.set_title("Full-Body Gap — FK RMS (BU)"); ax.set_ylabel("Gap FK RMS (BU)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        # Full body boundary jump
        ax = axes[1]
        for lbl, vals, col, mk in [
            ("SLERP", [mean_or_nan([e2_cpu[c]["runs"][f"{gt}|full_body|B1_slerp"]["boundary_jump_bu"] for c in b_clips]) for gt in g_tags], "#805ad5", "o"),
            ("PCHIP", [mean_or_nan([e2_cpu[c]["runs"][f"{gt}|full_body|B2_pchip"]["boundary_jump_bu"] for c in b_clips]) for gt in g_tags], "#38a169", "s"),
            ("UniMate Native", [mean_or_nan([v["boundary_jump_bu"] for k, v in e2b_gpu.items() if k.split("|")[1] == gt]) for gt in g_tags], "#e53e3e", "^"),
        ]:
            ax.plot(range(4), vals, marker=mk, color=col, linewidth=2.0, label=lbl)
        ax.set_xticks(range(4)); ax.set_xticklabels(g_lbls)
        ax.set_title("Full-Body Gap — Boundary Jump (BU)"); ax.set_ylabel("Max Boundary Step (BU)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        # Single-limb gaps (if run)
        ax = axes[2]
        if e2l_gpu:
            l_clips = sorted({k.split("|")[0] for k in e2l_gpu.keys()})
            for scope, col_i, col_u in [("left_arm", "#38a169", "#dd6b20"), ("right_leg", "#3182ce", "#c53030")]:
                ax.plot(range(4), [mean_or_nan([e2_cpu[c]["runs"][f"{gt}|{scope}|B2_pchip"]["nkf_fk_all_rel_bu"] for c in l_clips]) for gt in g_tags],
                        marker="s", linestyle="--", color=col_i, linewidth=1.8, label=f"{scope} PCHIP")
                ax.plot(range(4), [mean_or_nan([v["nkf_fk_all_rel_bu"] for k, v in e2l_gpu.items() if k.split("|")[1] == gt and k.split("|")[2] == scope]) for gt in g_tags],
                        marker="^", linestyle="-", color=col_u, linewidth=2.0, label=f"{scope} UniMate")
            ax.set_xticks(range(4)); ax.set_xticklabels(g_lbls)
            ax.set_title("Single-Limb Gap — Active Chain RMS"); ax.set_ylabel("Limb Gap FK RMS (BU)"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
        else:
            ax.text(0.5, 0.5, "Single-limb GPU run pending", ha="center", va="center")
        fig.suptitle("Exp 2: Continuous Missing Motion (Full-Body & Single-Limb Gaps)", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(PLOTS / "exp2_missing_gaps.png", dpi=160)
        plt.close(fig)

    # -------------------------------------------------------------
    # Plot 3: Exp 3 Dev — Flow Matching t_start Ablation (R0-R5)
    # -------------------------------------------------------------
    if e3_dev:
        dev_clips = sorted({k.split("|")[0] for k in e3_dev.keys()})
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
        methods_dev = [
            ("R2_pure_noise", "R2\nNoise\nt=0.00", "#c53030"),
            ("R3_slerp_high025", "R3\nSLERP\nt=0.25", "#e53e3e"),
            ("R3_slerp_med050", "R3\nSLERP\nt=0.50", "#ed8936"),
            ("R3_slerp_low075", "R3\nSLERP\nt=0.75", "#d69e2e"),
            ("R4_pchip_high025", "R4\nPCHIP\nt=0.25", "#4299e1"),
            ("R4_pchip_med050", "R4\nPCHIP\nt=0.50", "#3182ce"),
            ("R4_pchip_low075", "R4\nPCHIP\nt=0.75", "#2b6cb0"),
            ("R4_pchip_low075_R5", "R5\nPCHIP\n0.75+K", "#2f855a"),
        ]
        for row, task in enumerate(["K3_9", "G3_30"]):
            for col_i, (mk, title) in enumerate([
                ("nkf_fk_all_rel_bu", "Non-KF FK RMS (BU)"),
                ("boundary_jump_bu", "Boundary Jump (BU)"),
                ("jerk_p95", "Jerk P95 (BU/s³)"),
            ]):
                ax = axes[row, col_i]
                vals, cols, lbls = [], [], []
                # Add R0 SLERP & R1 PCHIP baselines first
                if task == "K3_9":
                    r0 = mean_or_nan([e1_cpu[c]["runs"]["K3_9|B1_slerp"][mk] for c in dev_clips])
                    r1 = mean_or_nan([e1_cpu[c]["runs"]["K3_9|B2_pchip"][mk] for c in dev_clips])
                else:
                    r0 = mean_or_nan([e2_cpu[c]["runs"]["G3_30|full_body|B1_slerp"][mk] for c in dev_clips])
                    r1 = mean_or_nan([e2_cpu[c]["runs"]["G3_30|full_body|B2_pchip"][mk] for c in dev_clips])
                vals.extend([r0, r1]); cols.extend(["#805ad5", "#38a169"]); lbls.extend(["R0\nSLERP", "R1\nPCHIP"])
                for mkey, mlbl, mc in methods_dev:
                    vals.append(mean_or_nan([v[mk] for k, v in e3_dev.items() if k.split("|")[1] == task and k.split("|")[2] == mkey]))
                    cols.append(mc); lbls.append(mlbl)
                bars = ax.bar(range(len(vals)), vals, color=cols)
                if mk == "jerk_p95":
                    ax.set_yscale("log")
                ax.set_xticks(range(len(vals))); ax.set_xticklabels(lbls, fontsize=6.6)
                ax.set_title(f"{task}: {title}", fontsize=10); ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Exp 3 (Dev Set): Flow Matching Partial-Noise Refinement Strength Ablation (t_start)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(PLOTS / "exp3_dev_tstart_ablation.png", dpi=160)
        plt.close(fig)

    # -------------------------------------------------------------
    # Plot 4: Exp 3 Held-Out Test Set (N07..N12, 4 seeds!)
    # -------------------------------------------------------------
    if e3_test:
        test_clips = sorted({k.split("|")[0] for k in e3_test.keys()})
        tasks = ["K3_9", "G2_20", "G3_30", "G4_45"]
        # Infer frozen t_start tag from keys
        ts_keys = sorted({k.split("|")[2] for k in e3_test.keys() if k.split("|")[2].startswith("R3_slerp_t") and not k.endswith("_R5")})
        r3_tag = ts_keys[0] if ts_keys else "R3_slerp_t075"
        r4_tag = r3_tag.replace("R3_slerp_", "R4_pchip_")
        r5_tag = f"{r4_tag}_R5"
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        x = np.arange(len(tasks))
        w = 0.13
        mdefs = [
            ("R0 SLERP", "cpu_slerp", "#805ad5"),
            ("R1 PCHIP", "cpu_pchip", "#38a169"),
            ("R2 Pure Noise", "R2_pure_noise", "#c53030"),
            (f"R3 {r3_tag[-4:]}", r3_tag, "#ed8936"),
            (f"R4 {r4_tag[-4:]}", r4_tag, "#3182ce"),
            ("R5 +KinCorr", r5_tag, "#2f855a"),
        ]
        for ax, mk, title in [
            (axes[0], "nkf_fk_all_rel_bu", "Non-KF / Gap FK RMS (BU)"),
            (axes[1], "boundary_jump_bu", "Boundary Jump (BU)"),
            (axes[2], "jerk_p95", "Jerk P95 (BU/s³, log)"),
        ]:
            for mi, (mlbl, mkey, col) in enumerate(mdefs):
                means, stds = [], []
                for tk in tasks:
                    if mkey == "cpu_slerp":
                        arr = [e1_cpu[c]["runs"]["K3_9|B1_slerp"][mk] if tk == "K3_9" else e2_cpu[c]["runs"][f"{tk}|full_body|B1_slerp"][mk] for c in test_clips]
                    elif mkey == "cpu_pchip":
                        arr = [e1_cpu[c]["runs"]["K3_9|B2_pchip"][mk] if tk == "K3_9" else e2_cpu[c]["runs"][f"{tk}|full_body|B2_pchip"][mk] for c in test_clips]
                    else:
                        arr = [v[mk] for k, v in e3_test.items() if k.split("|")[1] == tk and k.split("|")[2] == mkey]
                    means.append(mean_or_nan(arr)); stds.append(std_or_zero(arr))
                ax.bar(x + (mi - 2.5) * w, means, w, yerr=stds if not mkey.startswith("cpu") else None,
                       color=col, label=mlbl, capsize=2, error_kw={"lw": 0.8})
            if mk == "jerk_p95":
                ax.set_yscale("log")
            ax.set_xticks(x); ax.set_xticklabels(tasks)
            ax.set_title(title, fontsize=10.5); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7)
        fig.suptitle("Exp 3 (Held-Out Test Set N07–N12, 4 Seeds, Frozen Params): R0–R5 Comparison", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        fig.savefig(PLOTS / "exp3_test_heldout_comparison.png", dpi=160)
        plt.close(fig)

    # Save flat summary CSV of all GPU runs
    rows = []
    for src_name, d in [("exp1", e1_gpu), ("exp2_body", e2b_gpu), ("exp2_limb", e2l_gpu), ("exp3_dev", e3_dev), ("exp3_test", e3_test)]:
        for k, v in d.items():
            parts = k.split("|")
            row = {"phase": src_name, "key": k, "clip": parts[0], "dataset": v.get("dataset", ""),
                   "t_start": v.get("t_start"), "init_method": v.get("init_method", ""),
                   "seed": parts[-1], "elapsed_s": v.get("elapsed_s")}
            for mk in ("kf_fk_all_rel_bu", "nkf_fk_all_rel_bu", "nkf_rot_mean_deg", "boundary_jump_bu",
                       "jerk_p95", "velocity_err_bu_s", "inactive_motion_bu", "foot_sliding_bu_s"):
                row[mk] = v.get(mk)
            rows.append(row)
    if rows:
        csv_p = EXP / "metrics/all_gpu_runs_summary.csv"
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"[Analyze] Saved {csv_p} ({len(rows)} rows)")

    print(f"[Analyze] Generated plots in {PLOTS}")


if __name__ == "__main__":
    main()
