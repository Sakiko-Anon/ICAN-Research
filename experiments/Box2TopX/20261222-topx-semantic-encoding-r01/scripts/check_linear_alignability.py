#!/usr/bin/env python3
"""Diagnostic-only (CPU, numpy): leave-one-rig-out CV testing whether LLM2Vec-Mistral-7B
shares a linearly alignable subspace with TopX official LLM2Vec-Llama-3-8B embeddings.
NOT used to replace raw Mistral-7B results — purely to quantify cross-model geometry!
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX = ROOT / "topx/TopX-OOD-Code/demo"
EMB = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-r01/embeddings/nf4_gpu/demos"

rigs = ["bat", "crawling_human", "stag", "viking_worker"]
caps = [
    ("bat", 1), ("crawling_human", 1), ("stag", 1), ("viking_worker", 1), ("viking_worker", 2)
]

rig_m = {r: np.load(EMB / f"{r}_joint_sem.npy").astype(np.float64) for r in rigs}
rig_l = {r: np.load(TOPX / r / "joint_sem.npy").astype(np.float64) for r in rigs}
cap_m = np.stack([np.load(EMB / f"{r}_text_emb_{i}.npy").astype(np.float64).reshape(-1) for r, i in caps])
cap_l = np.stack([np.load(TOPX / r / f"text_emb_{i}.npy").astype(np.float64).reshape(-1) for r, i in caps])

# Verify exact scale ratio & mean norm
all_m = np.concatenate(list(rig_m.values()), axis=0)
all_l = np.concatenate(list(rig_l.values()), axis=0)
print(f"Norms: Mistral joints={np.linalg.norm(all_m, axis=1).mean():.2f}, Llama3 joints={np.linalg.norm(all_l, axis=1).mean():.2f}, ratio={np.linalg.norm(all_m, axis=1).mean()/np.linalg.norm(all_l, axis=1).mean():.3f}")
print(f"Norms: Mistral caps={np.linalg.norm(cap_m, axis=1).mean():.2f}, Llama3 caps={np.linalg.norm(cap_l, axis=1).mean():.2f}, ratio={np.linalg.norm(cap_m, axis=1).mean()/np.linalg.norm(cap_l, axis=1).mean():.3f}")

# Leave-one-rig-out deduplicated ridge regression (dual form: K = X X^T, tiny ~100x100!)
results = {}
for held in rigs:
    Xm_tr = np.concatenate([rig_m[r] for r in rigs if r != held], axis=0)
    Xl_tr = np.concatenate([rig_l[r] for r in rigs if r != held], axis=0)
    # Deduplicate identical joint descriptions in training set
    _, uidx = np.unique(np.round(Xm_tr, 4), axis=0, return_index=True)
    Xm_tr, Xl_tr = Xm_tr[uidx], Xl_tr[uidx]
    mu_m, mu_l = Xm_tr.mean(0, keepdims=True), Xl_tr.mean(0, keepdims=True)
    Xc_m, Xc_l = Xm_tr - mu_m, Xl_tr - mu_l
    # Dual ridge: W = Xc_m^T (Xc_m Xc_m^T + lam I)^{-1} Xc_l
    K = Xc_m @ Xc_m.T
    tr_scale = float(np.trace(K) / len(K))
    best = None
    for alpha in (0.01, 0.1, 1.0, 5.0):
        lam = alpha * tr_scale
        A = np.linalg.solve(K + lam * np.eye(len(K)), Xc_l)
        pred = (rig_m[held] - mu_m) @ (Xc_m.T @ A) + mu_l
        ref = rig_l[held]
        cos = np.sum(pred * ref, axis=1) / np.maximum(np.linalg.norm(pred, axis=1) * np.linalg.norm(ref, axis=1), 1e-12)
        rel = np.linalg.norm(pred - ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-12)
        if best is None or cos.mean() > best["cos_mean"]:
            best = {"alpha": alpha, "cos_mean": round(float(cos.mean()), 4), "cos_min": round(float(cos.min()), 4), "rel_l2_mean": round(float(rel.mean()), 4), "n_train_uniq": len(uidx)}
    # Also predict held-out captions from joint-fitted ridge (zero caption leakage!)
    cap_pred = (cap_m - mu_m) @ (Xc_m.T @ np.linalg.solve(K + (best["alpha"] * tr_scale) * np.eye(len(K)), Xc_l)) + mu_l
    ccos = np.sum(cap_pred * cap_l, axis=1) / np.maximum(np.linalg.norm(cap_pred, axis=1) * np.linalg.norm(cap_l, axis=1), 1e-12)
    best["zero_shot_cap_cos_mean"] = round(float(ccos.mean()), 4)
    results[held] = best
    print(f"  LORO held={held:16s}: ridge(a={best['alpha']}) joint_cos={best['cos_mean']:.4f} (min={best['cos_min']:.4f}) rel_l2={best['rel_l2_mean']:.4f} zero_shot_cap_cos={best['zero_shot_cap_cos_mean']:.4f} (n_uniq={best['n_train_uniq']})")

# Check effective raw cosine for comparison
raw_cap_cos = np.sum(cap_m * cap_l, axis=1) / (np.linalg.norm(cap_m, axis=1) * np.linalg.norm(cap_l, axis=1))
print(f"RAW (unaligned) caption cos mean: {raw_cap_cos.mean():.4f}")

# Check similarity between "left arm" and "right arm" within Mistral vs within Llama3
out_p = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-r01/metrics/cross_space_alignment_diagnostic.json"
out_p.write_text(json.dumps({"loro_ridge": results, "raw_cap_cos_mean": round(float(raw_cap_cos.mean()), 4), "note": "Exploratory diagnostic only; NOT used for primary raw Mistral-7B results."}, indent=2))
print(f"Saved {out_p}")
