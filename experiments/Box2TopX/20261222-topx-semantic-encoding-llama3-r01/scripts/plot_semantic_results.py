#!/usr/bin/env python3
"""Generate publication-quality Chinese/English comparison plots for 20261222-topx-semantic-encoding-llama3-r01.
Run in `unimate` conda env (has matplotlib).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
PLOT_DIR = EXP / "comparisons/plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
})


def plot_embedding_alignment():
    p = EXP / "metrics/embedding_verification.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    modes = list(d.get("vector_comparisons", {}).keys())
    if not modes:
        return
    mode = "nf4_gpu" if "nf4_gpu" in modes else modes[0]
    vc = d["vector_comparisons"][mode]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    # Left: Cosine similarity vs Official Llama-3 embeddings
    labels, cos_vals, pair_vals = [], [], []
    for k, v in vc.get("captions", {}).items():
        labels.append("cap:" + k.replace("_text_emb_", "_"))
        cos_vals.append(v["cosine_mean"])
        pair_vals.append(np.nan)
    for k, v in vc.get("rigs", {}).items():
        labels.append("rig:" + k)
        cos_vals.append(v["cosine_mean"])
        pair_vals.append(v.get("pairwise_sim_corr") if v.get("pairwise_sim_corr") is not None else np.nan)

    x = np.arange(len(labels))
    axes[0].bar(x, cos_vals, color=["#4e79a7" if l.startswith("cap:") else "#f28e2b" for l in labels])
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("Cosine Similarity vs Official Llama-3")
    axes[0].set_title(f"Direct Vector Alignment ({mode})")
    axes[0].set_ylim(-0.3, 1.05)

    # Right: Rotation-invariant pairwise similarity correlation
    rlabs, rvals = [], []
    if vc.get("captions_pairwise_sim_corr") is not None:
        rlabs.append("all_captions")
        rvals.append(vc["captions_pairwise_sim_corr"])
    for k, v in vc.get("rigs", {}).items():
        if v.get("pairwise_sim_corr") is not None:
            rlabs.append("rig:" + k)
            rvals.append(v["pairwise_sim_corr"])
    if rlabs:
        rx = np.arange(len(rlabs))
        axes[1].bar(rx, rvals, color="#59a14f")
        axes[1].axhline(0.0, color="k", lw=0.8)
        axes[1].set_xticks(rx)
        axes[1].set_xticklabels(rlabs, rotation=24, ha="right", fontsize=8)
        axes[1].set_ylabel("Pearson r (pairwise cosine matrix)")
        axes[1].set_title("Rotation-Invariant Geometry Correlation")
        axes[1].set_ylim(-0.3, 1.05)

    fig.suptitle("LLM2Vec-Llama-3-8B vs Official TopX Llama-3-8B Precomputed Embeddings", fontsize=11, y=1.02)
    out_p = PLOT_DIR / "embedding_alignment_llama3_vs_official.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"[Plot] {out_p.name}")


def plot_semantic_ablation():
    p = EXP / "metrics/semantic_ablation.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text(encoding="utf-8"))
    prompts = ["xbot_left_arm_raise_obj", "xbot_right_arm_raise_obj", "xbot_right_leg_knee_obj", "xbot_idle_obj"]
    groups = ["A_cached_zero", "B_cached_text", "C_native_zero", "D_native_text"]
    colors = ["#bab0ac", "#4e79a7", "#f28e2b", "#e15759"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    metrics = [("left_arm_max_disp", "Left Arm Max Disp (s_rig norm)"),
               ("right_arm_max_disp", "Right Arm Max Disp (s_rig norm)"),
               ("right_leg_max_disp", "Right Leg Max Disp (s_rig norm)"),
               ("dir_fk_max_over_srig", "|Direct - FK| / s_rig")]
    for ax, (mk, mt) in zip(axes.flat, metrics):
        x = np.arange(len(prompts))
        w = 0.19
        for gi, g in enumerate(groups):
            vals = []
            for pk in prompts:
                sub = [r[mk] for r in rows if r["prompt_key"] == pk and r["group"] == g and r["cfg_text"] == (1.0 if "zero" in g else 2.0)]
                vals.append(float(np.mean(sub)) if sub else 0.0)
            ax.bar(x + (gi - 1.5) * w, vals, w, label=g, color=colors[gi])
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("xbot_", "").replace("_obj", "") for s in prompts], rotation=18, ha="right", fontsize=8)
        ax.set_title(mt)
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.suptitle("4-Group Semantic Ablation (A/B/C/D, Llama-3-8B text & joint_sem vs cached/zero)", fontsize=11, y=1.02)
    fig.subplots_adjust(hspace=0.44, wspace=0.22)
    out_p = PLOT_DIR / "semantic_ablation_abcd.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"[Plot] {out_p.name}")


def plot_retest_comparison():
    p = EXP / "metrics/box2topx_semantic_retest.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    methods = ["B1_SLERP", "B2_PCHIP", "T3_no_sem", "T3_full_sem", "T4_R5_no_sem", "T4_R5_full_sem"]
    colors = ["#9c755f", "#76b7b2", "#bab0ac", "#e15759", "#4e79a7", "#59a14f"]
    conds = ["K3_9", "G2_20", "G3_30"]
    datasets = [("D2_real_m5_proxy", "Simple_Test (D2, M5 Proxy)"), ("D3_test", "D3 Held-Out Test (N07-N12)")]

    def pick_metric(row, keys):
        for k in keys:
            if k in row and row[k] is not None:
                return float(row[k])
        return np.nan

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    for di, (ds, dtitle) in enumerate(datasets):
        for mi, (mkeys, mlabel) in enumerate([
            (["nkf_fk_all_rel_bu"], "Non-KF FK RMS (Rel, BU)"),
            (["jerk_p95"], "Jerk P95 (log scale)"),
        ]):
            ax = axes[di, mi]
            x = np.arange(len(conds))
            w = 0.13
            for idx, mname in enumerate(methods):
                vals = []
                for c in conds:
                    sub = [pick_metric(v, mkeys) for v in data.values() if v.get("dataset") == ds and v.get("condition") == c and v.get("method") == mname]
                    sub = [s for s in sub if np.isfinite(s)]
                    vals.append(float(np.mean(sub)) if sub else 0.0)
                ax.bar(x + (idx - 2.5) * w, vals, w, label=mname, color=colors[idx])
            ax.set_xticks(x)
            ax.set_xticklabels(conds)
            if "log" in mlabel:
                ax.set_yscale("log")
            ax.set_title(f"{dtitle} — {mlabel}")
    axes[0, 0].legend(fontsize=7, ncol=3)
    fig.suptitle("Box2TopX Retest: No Semantics vs Llama-3-8B Full Semantics vs Interpolation", fontsize=11, y=1.01)
    out_p = PLOT_DIR / "box2topx_semantic_retest.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"[Plot] {out_p.name}")


def plot_native_lr_speed():
    p = EXP / "metrics/native_text_tests.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text(encoding="utf-8"))
    keys = [
        ("xbot_left_arm_raise_obj", "L arm raise"),
        ("xbot_right_arm_raise_obj", "R arm raise"),
        ("xbot_left_leg_knee_hum", "L leg knee"),
        ("xbot_right_leg_knee_obj", "R leg knee"),
        ("xbot_left_arm_fast_obj", "L arm fast"),
        ("xbot_left_arm_slow_obj", "L arm slow"),
        ("xbot_idle_obj", "Idle"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(keys))
    w = 0.2
    for gi, (mk, lbl, col) in enumerate([
        ("left_arm_max_disp", "Left Arm", "#4e79a7"),
        ("right_arm_max_disp", "Right Arm", "#e15759"),
        ("left_leg_max_disp", "Left Leg", "#76b7b2"),
        ("right_leg_max_disp", "Right Leg", "#f28e2b"),
    ]):
        vals = [float(np.mean([r[mk] for r in rows if r["prompt_key"] == k])) for k, _ in keys]
        axes[0].bar(x + (gi - 1.5) * w, vals, w, label=lbl, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l for _, l in keys], rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Max Limb Displacement")
    axes[0].set_title("L/R Limb Selectivity (Llama-3-8B text+joint_sem)")
    axes[0].legend(fontsize=7.5, ncol=2)

    s_keys = [("xbot_left_arm_slow_obj", "slow (obj)"), ("xbot_left_arm_fast_obj", "fast (obj)"),
              ("xbot_left_arm_slow_hum", "slow (hum)"), ("xbot_left_arm_fast_hum", "fast (hum)")]
    sx = np.arange(len(s_keys))
    spds = [float(np.mean([r["left_arm_max_spd"] for r in rows if r["prompt_key"] == k])) for k, _ in s_keys]
    axes[1].bar(sx, spds, color=["#76b7b2", "#e15759", "#4e79a7", "#f28e2b"])
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([l for _, l in s_keys], fontsize=8.5)
    axes[1].set_ylabel("Left Arm Peak Speed (units/s)")
    axes[1].set_title("Speed Modifier Control (slow vs fast)")

    out_p = PLOT_DIR / "native_text_lr_speed.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"[Plot] {out_p.name}")


def main():
    plot_embedding_alignment()
    plot_native_lr_speed()
    plot_semantic_ablation()
    plot_retest_comparison()
    print("Plots done.")


if __name__ == "__main__":
    main()
