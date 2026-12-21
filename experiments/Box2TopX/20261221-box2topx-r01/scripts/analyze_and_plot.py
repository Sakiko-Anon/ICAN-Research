#!/usr/bin/env python3
"""Aggregate all Box2TopX metrics vs reused 20261221 B1/B2/U1/U2 baselines and generate diagnostic plots."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"
UNI = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01"
PLOT_DIR = EXP / "comparisons/plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def mean_std(vals):
    a = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    if len(a) == 0:
        return None, None
    return round(float(a.mean()), 4), round(float(a.std()), 4)


def main():
    summary = {}
    t_cfg = json.loads((EXP / "metrics/frozen_t_start.json").read_text()) if (EXP / "metrics/frozen_t_start.json").exists() else {"t_start": 0.75, "t_tag": "t075"}
    t_tag = t_cfg["t_tag"]

    # Load TopX held-out test & UniMate held-out test
    uni_test = json.loads((UNI / "metrics/exp3_test.json").read_text())
    uni_test_sum = json.loads((UNI / "metrics/exp3_test_summary.json").read_text())
    topx_test = json.loads((EXP / "metrics/stage4_test.json").read_text()) if (EXP / "metrics/stage4_test.json").exists() else {}

    held_out = {}
    for cond in ("K3_9", "G2_20", "G3_30", "G4_45"):
        held_out[cond] = {}
        # Reuse UniMate R0/R1/R2/R4/R5 verbatim
        if cond in uni_test_sum:
            for k, v in uni_test_sum[cond].items():
                held_out[cond][k] = v
        # Add TopX methods
        for ml, out_name in [
            ("T3_pure_noise", "T3_TopX_PureNoise"),
            (f"T4_pchip_{t_tag}", f"T4_TopX_PCHIP_{t_tag}"),
            (f"T4_pchip_{t_tag}_R5", f"T4_TopX_PCHIP_{t_tag}_R5"),
        ]:
            rows = [v for v in topx_test.values() if v.get("condition") == cond and v.get("method") == ml]
            if not rows:
                continue
            # Per-clip seed std
            by_clip = {}
            for r in rows:
                by_clip.setdefault(r["clip"], []).append(r["nkf_fk_all_rel_bu"])
            seed_sd = float(np.mean([np.std(v) for v in by_clip.values()]))
            held_out[cond][out_name] = {
                "nkf_fk": mean_std([r["nkf_fk_all_rel_bu"] for r in rows])[0],
                "rot_d": round(float(np.mean([r["nkf_rot_mean_deg"] for r in rows])), 2),
                "bdry": mean_std([r["boundary_jump_bu"] for r in rows])[0],
                "jerk95": round(float(np.mean([r["jerk_p95"] for r in rows])), 1),
                "vel_e": mean_std([r["velocity_err_bu_s"] for r in rows])[0],
                "fslide": mean_std([r["foot_sliding_bu_s"] for r in rows])[0],
                "kf_err": mean_std([r["kf_fk_all_rel_bu"] for r in rows])[0],
                "dir_fk": mean_std([r.get("direct_minus_fk_rms_bu", 0.0) for r in rows])[0],
                "seed_sd": round(seed_sd, 4),
                "time_s": round(float(np.mean([r.get("elapsed_s", 0.0) for r in rows])), 2),
                "vram_mb": round(float(np.mean([r.get("peak_vram_mb", 0.0) for r in rows])), 1),
            }
    summary["held_out_D3_test"] = held_out

    # Stage 5 long-sequence summary
    s5_p = EXP / "metrics/stage5_longseq.json"
    if s5_p.exists():
        s5 = json.loads(s5_p.read_text())
        full_d2 = s5["full_length_D2"]
        methods = {}
        for k, v in full_d2.items():
            m = v["method"]
            # collapse seeds for readable table
            m_base = m.replace("_s42", "").replace("_s43", "")
            methods.setdefault(m_base, []).append(v)
        s5_table = {}
        for m, rows in sorted(methods.items()):
            s5_table[m] = {
                "all_fk_rel": mean_std([r["all_fk_rel_bu"] for r in rows])[0],
                "nkf_fk_rel": mean_std([r["nkf_fk_rel_bu"] for r in rows])[0],
                "rot_all_deg": round(float(np.mean([r["rot_all_deg"] for r in rows])), 2),
                "jerk95": round(float(np.mean([r["jerk_p95"] for r in rows])), 1),
                "root_drift": mean_std([r["root_drift_bu"] for r in rows])[0],
                "seam_step": mean_std([r["unimate_60f_seam_step_bu"] for r in rows])[0],
                "dir_fk": mean_std([r.get("direct_minus_fk_rms_bu") for r in rows])[0],
                "time_s": mean_std([r.get("elapsed_s") for r in rows])[0],
                "vram_mb": mean_std([r.get("peak_vram_mb") for r in rows])[0],
            }
        summary["stage5_longseq_summary"] = s5_table
        summary["native_length_scaling"] = s5["native_length_scaling"]

    # Stage 4 D2 real win60 summary
    d2_p = EXP / "metrics/stage4_d2_real60.json"
    if d2_p.exists():
        d2 = json.loads(d2_p.read_text())
        d2_sum = {}
        for v in d2.values():
            key = f"{v['condition']}|{v['method']}"
            d2_sum.setdefault(key, []).append(v)
        summary["d2_real60_summary"] = {
            k: {
                "kf_err": mean_std([r["kf_fk_all_rel_bu"] for r in rows])[0],
                "nkf_fk": mean_std([r["nkf_fk_all_rel_bu"] for r in rows])[0],
                "rot_d": round(float(np.mean([r["nkf_rot_mean_deg"] for r in rows])), 2),
                "jerk95": round(float(np.mean([r["jerk_p95"] for r in rows])), 1),
                "dir_fk": mean_std([r.get("direct_minus_fk_rms_bu") for r in rows])[0],
                "vram_mb": round(float(np.mean([r["peak_vram_mb"] for r in rows])), 1),
                "time_s": round(float(np.mean([r["elapsed_s"] for r in rows])), 2),
            }
            for k, rows in sorted(d2_sum.items())
        }

    # Stage 4 single-limb gaps summary
    limb_p = EXP / "metrics/stage4_limb_gaps.json"
    if limb_p.exists():
        ld = json.loads(limb_p.read_text())
        lsum = {}
        for v in ld.values():
            key = f"{v['condition']}|{v['method']}"
            lsum.setdefault(key, []).append(v)
        summary["limb_gaps_summary"] = {
            k: {
                "nkf_fk": mean_std([r["nkf_fk_all_rel_bu"] for r in rows])[0],
                "inactive": mean_std([r["inactive_motion_bu"] for r in rows])[0],
                "rot_d": round(float(np.mean([r["nkf_rot_mean_deg"] for r in rows])), 2),
                "jerk95": round(float(np.mean([r["jerk_p95"] for r in rows])), 1),
                "dir_fk": mean_std([r.get("direct_minus_fk_rms_bu") for r in rows])[0],
            }
            for k, rows in sorted(lsum.items())
        }

    (EXP / "metrics/comparison_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {EXP / 'metrics/comparison_summary.json'}")

    # Plots (run under env with matplotlib if available; otherwise clean fallback)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Note] matplotlib not in this env; skipping PNG plots here (run in unimate/s1bbox env).")
        return

    # Plot 1: Held-out D3_test Non-KF FK RMS & Jerk P95 across K3_9, G2_20, G3_30, G4_45
    conds = ["K3_9", "G2_20", "G3_30", "G4_45"]
    mlist = [
        ("R0_SLERP", "B1 SLERP", "#7f8c8d"),
        ("R1_PCHIP", "B2 PCHIP", "#2c3e50"),
        ("R2_pure_noise", "U1 UniMate Pure", "#e74c3c"),
        ("R4_pchip_t075", "U2 UniMate R4", "#e67e22"),
        ("T3_TopX_PureNoise", "T3 TopX Pure", "#8e44ad"),
        (f"T4_TopX_PCHIP_{t_tag}", f"T4 TopX {t_tag}", "#2980b9"),
        (f"T4_TopX_PCHIP_{t_tag}_R5", "T4+R5 TopX", "#27ae60"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(conds))
    bw = 0.11
    for i, (mk, lbl, col) in enumerate(mlist):
        fk_v = [held_out[c].get(mk, {}).get("nkf_fk") or 0.0 for c in conds]
        jk_v = [held_out[c].get(mk, {}).get("jerk95") or 0.0 for c in conds]
        axes[0].bar(x + (i - len(mlist) / 2) * bw, fk_v, width=bw, label=lbl, color=col)
        axes[1].bar(x + (i - len(mlist) / 2) * bw, jk_v, width=bw, label=lbl, color=col)
    axes[0].set_title("Held-out D3 Test: Non-KF FK RMS (BU, lower better)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(conds); axes[0].set_ylabel("FK RMS (BU)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].set_title("Held-out D3 Test: Jerk P95 (log scale, lower better)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(conds); axes[1].set_ylabel("Jerk P95 (BU/s³)")
    axes[1].set_yscale("log"); axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "heldout_d3_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Long-sequence scaling (60/120/180/240f runtime & VRAM)
    if "native_length_scaling" in summary:
        sc = summary["native_length_scaling"]
        Ls = [r["frames"] for r in sc]
        ts = [r["elapsed_s"] for r in sc]
        vs = [r["peak_vram_mb"] for r in sc]
        fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
        ax1.plot(Ls, ts, "o-", color="#2980b9", linewidth=2, label="Runtime (s)")
        ax1.set_xlabel("Sequence Length (frames @ 30 FPS)")
        ax1.set_ylabel("Runtime (s)", color="#2980b9")
        ax1.set_xticks(Ls); ax1.grid(alpha=0.3)
        ax2 = ax1.twinx()
        ax2.plot(Ls, vs, "s--", color="#e74c3c", linewidth=2, label="Peak VRAM (MB)")
        ax2.set_ylabel("Peak VRAM (MB)", color="#e74c3c")
        plt.title("TopX Native Single-Window Scaling on RTX 5060 8GB (X-Bot 52)")
        fig.tight_layout()
        fig.savefig(PLOT_DIR / "longseq_scaling.png", dpi=150)
        plt.close(fig)

    # Plot 3: Long-sequence full Simple_Test comparison
    if "stage5_longseq_summary" in summary:
        st = summary["stage5_longseq_summary"]
        names = list(st.keys())
        fks = [st[n]["all_fk_rel"] or 0.0 for n in names]
        jks = [st[n]["jerk95"] or 0.0 for n in names]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        y = np.arange(len(names))
        axes[0].barh(y, fks, color="#34495e")
        axes[0].set_yticks(y); axes[0].set_yticklabels(names, fontsize=8)
        axes[0].set_xlabel("All-Frame FK RMS vs M5 Proxy (BU)")
        axes[0].set_title("Full Simple_Test (115-221f): FK Error")
        axes[0].grid(axis="x", alpha=0.3)
        axes[1].barh(y, jks, color="#c0392b")
        axes[1].set_yticks(y); axes[1].set_yticklabels(names, fontsize=8)
        axes[1].set_xlabel("Jerk P95 (BU/s³, log scale)")
        axes[1].set_xscale("log")
        axes[1].set_title("Full Simple_Test (115-221f): Jitter")
        axes[1].grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / "stage5_longseq_comparison.png", dpi=150)
        plt.close(fig)
    print(f"Saved plots to {PLOT_DIR}")


if __name__ == "__main__":
    main()
