#!/usr/bin/env python3
"""Aggregate all Stage 3/4/5 + UniMate metrics and render publication-quality plots!
Run in `unimate` conda env (has matplotlib + pandas/numpy).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-position-rotation-control-r01")
MDIR = EXP / "metrics"
PDIR = EXP / "comparisons/plots"
PDIR.mkdir(parents=True, exist_ok=True)


def load_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fval(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def mean_safe(vals: list[float]) -> float:
    arr = [v for v in vals if np.isfinite(v)]
    return float(np.mean(arr)) if arr else float("nan")


def main():
    syn_rows = load_csv(MDIR / "stage3_4_results_synthetic.csv")
    dev_rows = load_csv(MDIR / "stage3_4_results_dev.csv")
    tst_rows = load_csv(MDIR / "stage3_4_results_test.csv")
    db_rows = load_csv(MDIR / "stage5_dancingbox_results.csv")
    uni_rows = load_csv(MDIR / "stage4_unimate_results.csv")
    all_rows = syn_rows + dev_rows + tst_rows

    # 1. Summary JSON by (split, density, cond_id, method)
    summary = {}
    grp = defaultdict(list)
    for r in all_rows:
        grp[(r["dataset"], r["density"], r["cond_id"], r["method"])].append(r)
    for k, rs in sorted(grp.items()):
        ds, dens, cid, meth = k
        sk = f"{ds}|{dens}|{cid}|{meth}"
        summary[sk] = {
            "n": len(rs),
            "direct_pos_rms": round(mean_safe([fval(x["direct_pos_rms"]) for x in rs]), 5),
            "fk_pos_rms": round(mean_safe([fval(x["fk_pos_rms"]) for x in rs]), 5),
            "rc_fk_pos_rms": round(mean_safe([fval(x["rc_fk_pos_rms"]) for x in rs]), 5),
            "direct_minus_fk_rms": round(mean_safe([fval(x["direct_minus_fk_rms"]) for x in rs]), 5),
            "obs_direct_rms": round(mean_safe([fval(x["obs_direct_rms"]) for x in rs]), 5),
            "obs_fk_rms": round(mean_safe([fval(x["obs_fk_rms"]) for x in rs]), 5),
            "unobs_fk_rms": round(mean_safe([fval(x["unobs_fk_rms"]) for x in rs]), 5),
            "rot_err_deg": round(mean_safe([fval(x["rot_err_deg"]) for x in rs]), 2),
            "swing_err_deg": round(mean_safe([fval(x["swing_err_deg"]) for x in rs]), 2),
            "twist_err_deg": round(mean_safe([fval(x["twist_err_deg"]) for x in rs]), 2),
            "root_drift_3d": round(mean_safe([fval(x["root_drift_3d"]) for x in rs]), 5),
            "bone_len_max_err": round(mean_safe([fval(x["bone_len_max_err"]) for x in rs]), 8),
            "inactive_motion_rms": round(mean_safe([fval(x["inactive_motion_rms"]) for x in rs]), 5),
            "jerk_p95": round(mean_safe([fval(x["jerk_p95"]) for x in rs]), 2),
            "boundary_jump": round(mean_safe([fval(x["boundary_jump"]) for x in rs]), 5),
            "decoupled_rate": round(float(np.mean([x["direct_fk_decoupled"] == "True" for x in rs])), 3),
            "elapsed_s": round(mean_safe([fval(x["elapsed_s"]) for x in rs]), 2),
            "peak_vram_mb": round(mean_safe([fval(x["peak_vram_mb"]) for x in rs]), 1),
        }

    # DB summary by route
    db_sum = {}
    dbg = defaultdict(list)
    for r in db_rows:
        dbg[r["route"]].append(r)
    for route, rs in sorted(dbg.items()):
        db_sum[route] = {
            "n": len(rs),
            "bbox_dir_err_deg": round(mean_safe([fval(x["bbox_dir_err_deg"]) for x in rs]), 2),
            "direct_pos_rms": round(mean_safe([fval(x["direct_pos_rms"]) for x in rs]), 5),
            "fk_pos_rms": round(mean_safe([fval(x["fk_pos_rms"]) for x in rs]), 5),
            "direct_minus_fk_rms": round(mean_safe([fval(x["direct_minus_fk_rms"]) for x in rs]), 5),
            "obs_direct_rms": round(mean_safe([fval(x["obs_direct_rms"]) for x in rs]), 5),
            "obs_fk_rms": round(mean_safe([fval(x["obs_fk_rms"]) for x in rs]), 5),
            "rot_err_deg": round(mean_safe([fval(x["rot_err_deg"]) for x in rs]), 2),
            "inactive_motion_rms": round(mean_safe([fval(x["inactive_motion_rms"]) for x in rs]), 5),
            "jerk_p95": round(mean_safe([fval(x["jerk_p95"]) for x in rs]), 2),
        }

    (MDIR / "summary_tables.json").write_text(
        json.dumps({"stage3_4": summary, "stage5_dancingbox": db_sum, "stage4_unimate_n": len(uni_rows)}, indent=2),
        encoding="utf-8",
    )

    # ---- Plot 1: C1-C6 Direct vs FK Position Error (Held-out Test N07-N12, Dense60) ----
    conds = ["C1", "C2", "C3", "C3_root", "C4", "C5", "C6"]
    t3_d = [mean_safe([fval(r["direct_pos_rms"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T3_TopX_Pure"]) for c in conds]
    t3_f = [mean_safe([fval(r["fk_pos_rms"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T3_TopX_Pure"]) for c in conds]
    t3_rc = [mean_safe([fval(r["rc_fk_pos_rms"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T3_TopX_Pure"]) for c in conds]
    t4_f = [mean_safe([fval(r["fk_pos_rms"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T4_TopX_Guided"]) for c in conds]
    if any(np.isfinite(x) for x in t3_f):
        x = np.arange(len(conds))
        w = 0.21
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        ax.bar(x - 1.5 * w, t3_d, w, label="T3 Direct Pos RMS", color="#4C78A8")
        ax.bar(x - 0.5 * w, t3_f, w, label="T3 FK Pos RMS", color="#E45756")
        ax.bar(x + 0.5 * w, t3_rc, w, label="T3 Root-Centered FK RMS", color="#F58518")
        ax.bar(x + 1.5 * w, t4_f, w, label="T4 Guided FK Pos RMS", color="#54A24B")
        ax.set_xticks(x)
        ax.set_xticklabels(conds, fontsize=10)
        ax.set_ylabel("Position RMS Error (BU)")
        ax.set_title("D3 Held-out Test (N07-N12, Dense60): Direct vs FK Position Error Across C1-C6")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PDIR / "fig1_c1_c6_direct_vs_fk_test.png", dpi=160)
        plt.close(fig)

    # ---- Plot 2: Rotation Error & Direct-FK Decoupling Gap (Held-out Test, Dense60) ----
    if any(np.isfinite(x) for x in t3_f):
        t3_rot = [mean_safe([fval(r["rot_err_deg"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T3_TopX_Pure"]) for c in conds]
        b1_rot = [mean_safe([fval(r["rot_err_deg"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "B1_IK"]) for c in conds]
        t4_rot = [mean_safe([fval(r["rot_err_deg"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T4_TopX_Guided"]) for c in conds]
        t3_gap = [mean_safe([fval(r["direct_minus_fk_rms"]) for r in tst_rows if r["density"] == "dense60" and r["cond_id"] == c and r["method"] == "T3_TopX_Pure"]) for c in conds]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        x = np.arange(len(conds))
        w = 0.26
        ax1.bar(x - w, b1_rot, w, label="B1 IK", color="#72B7B2")
        ax1.bar(x, t3_rot, w, label="T3 TopX Pure", color="#E45756")
        ax1.bar(x + w, t4_rot, w, label="T4 TopX Guided", color="#54A24B")
        ax1.set_xticks(x); ax1.set_xticklabels(conds)
        ax1.set_ylabel("Mean Local Rotation Error (deg)")
        ax1.set_title("Rotation Recovery (D3 Test, Dense60)")
        ax1.grid(axis="y", alpha=0.3); ax1.legend()

        ax2.bar(x, t3_gap, 0.55, color="#B279A2")
        ax2.set_xticks(x); ax2.set_xticklabels(conds)
        ax2.set_ylabel("|Direct - FK| RMS (BU)")
        ax2.set_title("TopX T3 Direct-vs-FK Self-Consistency Gap")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PDIR / "fig2_rot_err_and_gap_test.png", dpi=160)
        plt.close(fig)

    # ---- Plot 3: Axial Twist Unidentifiability (S09 Forearm Twist & S10 Wrist Roll) ----
    ax_clips = ["S09_forearm_axial_twist", "S10_wrist_roll"]
    ax_methods = ["B1_IK", "T3_TopX_Pure", "T4_TopX_Guided"]
    ax_conds = ["C1", "C2", "C3", "C5"]
    sw_vals = {}
    for cl in ax_clips:
        for cid in ax_conds:
            for m in ax_methods:
                rs = [r for r in syn_rows if r["clip"] == cl and r["cond_id"] == cid and r["method"] == m]
                if rs:
                    sw_vals[(cl, cid, m)] = (
                        mean_safe([fval(r["swing_err_deg"]) for r in rs]),
                        mean_safe([fval(r["twist_err_deg"]) for r in rs]),
                    )
    if sw_vals:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
        for ax, cl, ttl in zip(axes, ax_clips, ["S09 Forearm Axial Twist (0-90°)", "S10 Wrist Roll (0-90°)"]):
            x = np.arange(len(ax_conds))
            w = 0.25
            for i, (m, col) in enumerate(zip(ax_methods, ["#72B7B2", "#E45756", "#54A24B"])):
                tws = [sw_vals.get((cl, cid, m), (np.nan, np.nan))[1] for cid in ax_conds]
                sws = [sw_vals.get((cl, cid, m), (np.nan, np.nan))[0] for cid in ax_conds]
                ax.bar(x + (i - 1) * w, tws, w, label=f"{m} (twist)", color=col)
                ax.plot(x + (i - 1) * w, sws, "ko", markersize=4, label="swing (near 0)" if i == 0 else None)
            ax.set_xticks(x); ax.set_xticklabels(ax_conds)
            ax.set_title(ttl)
            ax.set_ylabel("Mean Error (deg)")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Position-Unidentifiable Axial Twist vs Identifiable Swing Error", fontsize=12)
        fig.tight_layout()
        fig.savefig(PDIR / "fig3_axial_twist_unidentifiability.png", dpi=160)
        plt.close(fig)

    # ---- Plot 4: Method Comparison on D3 Test (Dense60 vs K3_9 vs G2_20 on C2 & C5) ----
    dens_list = ["dense60", "K3_9", "G2_20"]
    meth_list = ["B1_IK", "B2_IK_SLERP", "B3_IK_PCHIP", "T3_TopX_Pure", "T4_TopX_Guided", "T4_R5", "T3_posthoc_fk_proj"]
    if tst_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        for ax, cid in zip(axes, ["C2", "C5"]):
            x = np.arange(len(dens_list))
            w = 0.115
            for i, m in enumerate(meth_list):
                vals = [mean_safe([fval(r["fk_pos_rms"]) for r in tst_rows if r["density"] == d and r["cond_id"] == cid and r["method"] == m]) for d in dens_list]
                lbl = m + ("*" if "posthoc" in m or "R5" in m else "")
                ax.bar(x + (i - len(meth_list) / 2 + 0.5) * w, vals, w, label=lbl)
            ax.set_xticks(x); ax.set_xticklabels(dens_list)
            ax.set_title(f"D3 Held-out Test: {cid} (* = post-hoc/isolated)")
            ax.set_ylabel("FK Position RMS (BU)")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=7.5)
        fig.suptitle("Recovery Method Comparison Across Temporal Observation Densities", fontsize=12)
        fig.tight_layout()
        fig.savefig(PDIR / "fig4_methods_density_comparison_test.png", dpi=160)
        plt.close(fig)

    # ---- Plot 5: Stage 5 DancingBox Real 6-Clip Routes ----
    if db_rows:
        routes = ["R4_DB_ik_full", "R1_DB_dir_only", "R2a_DB_pos_naive_bbox", "R2b_DB_pos_derived", "R3_DB_pos_dir", "R5_DB_ik_topx_guided"]
        short = ["R4 IK\n(proxy)", "R1 Dir\nonly", "R2a Naive\nBBox ctr", "R2b Derived\npos only", "R3 Pos\n+ Dir", "R5 IK+\nTopX"]
        dir_e = [db_sum.get(r, {}).get("bbox_dir_err_deg", np.nan) for r in routes]
        fk_e = [db_sum.get(r, {}).get("fk_pos_rms", np.nan) for r in routes]
        gap_e = [db_sum.get(r, {}).get("direct_minus_fk_rms", np.nan) for r in routes]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
        x = np.arange(len(routes))
        ax1.bar(x, dir_e, 0.6, color="#4C78A8")
        ax1.set_xticks(x); ax1.set_xticklabels(short, fontsize=8.5)
        ax1.set_ylabel("Mean Limb Axis Error vs BBox (deg)")
        ax1.set_title("Simple_Test (6 Real Clips): BBox Limb Direction Consistency")
        ax1.grid(axis="y", alpha=0.3)

        w = 0.35
        ax2.bar(x - w / 2, fk_e, w, label="FK Pos RMS vs M5 proxy", color="#E45756")
        ax2.bar(x + w / 2, gap_e, w, label="|Direct - FK| RMS", color="#B279A2")
        ax2.set_xticks(x); ax2.set_xticklabels(short, fontsize=8.5)
        ax2.set_ylabel("BU")
        ax2.set_title("Simple_Test: FK vs M5 Proxy & Direct-FK Gap")
        ax2.grid(axis="y", alpha=0.3); ax2.legend()
        fig.tight_layout()
        fig.savefig(PDIR / "fig5_dancingbox_real_routes.png", dpi=160)
        plt.close(fig)

    # ---- Plot 6: TopX vs UniMate (U1) Direct-vs-FK comparison on common clips ----
    uni_done = [r for r in uni_rows if r.get("status") == "DONE"]
    if uni_done:
        uc = ["C1", "C2", "C3_root", "C4", "C6"]
        u_fk = [mean_safe([fval(r["fk_pos_rms"]) for r in uni_done if r["cond_id"] == c]) for c in uc]
        u_gap = [mean_safe([fval(r["direct_minus_fk_rms"]) for r in uni_done if r["cond_id"] == c]) for c in uc]
        common_clips = {r["clip"] for r in uni_done}
        t_rows = [r for r in all_rows if r["clip"] in common_clips and r["density"] == "dense60" and r["method"] == "T3_TopX_Pure"]
        t_fk = [mean_safe([fval(r["fk_pos_rms"]) for r in t_rows if r["cond_id"] == c]) for c in uc]
        t_gap = [mean_safe([fval(r["direct_minus_fk_rms"]) for r in t_rows if r["cond_id"] == c]) for c in uc]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        x = np.arange(len(uc)); w = 0.34
        ax1.bar(x - w / 2, u_fk, w, label="U1 UniMate (HML-12)", color="#F58518")
        ax1.bar(x + w / 2, t_fk, w, label="T3 TopX (KTJD-17)", color="#4C78A8")
        ax1.set_xticks(x); ax1.set_xticklabels(uc)
        ax1.set_ylabel("FK Position RMS (BU)")
        ax1.set_title("TopX vs UniMate: FK Pos Error (4 Common Clips, Dense60)")
        ax1.grid(axis="y", alpha=0.3); ax1.legend()

        ax2.bar(x - w / 2, u_gap, w, label="U1 UniMate |RIC-FK|", color="#F58518")
        ax2.bar(x + w / 2, t_gap, w, label="T3 TopX |Direct-FK|", color="#4C78A8")
        ax2.set_xticks(x); ax2.set_xticklabels(uc)
        ax2.set_ylabel("|Direct - FK| RMS (BU)")
        ax2.set_title("Direct-vs-FK Decoupling Gap (C5 unsupported in UniMate)")
        ax2.grid(axis="y", alpha=0.3); ax2.legend()
        fig.tight_layout()
        fig.savefig(PDIR / "fig6_topx_vs_unimate.png", dpi=160)
        plt.close(fig)

    print(f"[Plot] Wrote summary_tables.json + plots in {PDIR}")


if __name__ == "__main__":
    main()
