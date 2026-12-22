#!/usr/bin/env python3
"""Verify re-encoded LLM2Vec embeddings against TopX official precomputed demo embeddings
and compare fixed-seed generated animations (run in `topx` conda env).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
CKPT = ROOT / "topx/models/topx.pt"
sys.path.insert(0, str(TOPX_REPO))

from scripts.generate import generate, load_model, rig_from_npz  # noqa: E402


def vec_stats(got: np.ndarray, ref: np.ndarray) -> dict:
    g = got.astype(np.float64).reshape(-1, got.shape[-1])
    r = ref.astype(np.float64).reshape(-1, ref.shape[-1])
    cos = np.sum(g * r, axis=-1) / np.maximum(np.linalg.norm(g, axis=-1) * np.linalg.norm(r, axis=-1), 1e-12)
    rel_l2 = np.linalg.norm(g - r, axis=-1) / np.maximum(np.linalg.norm(r, axis=-1), 1e-12)
    return {
        "cosine_min": round(float(cos.min()), 6),
        "cosine_mean": round(float(cos.mean()), 6),
        "cosine_max": round(float(cos.max()), 6),
        "rel_l2_mean": round(float(rel_l2.mean()), 6),
        "rel_l2_max": round(float(rel_l2.max()), 6),
        "max_abs": round(float(np.max(np.abs(g - r))), 6),
        "norm_got_mean": round(float(np.linalg.norm(g, axis=-1).mean()), 4),
        "norm_ref_mean": round(float(np.linalg.norm(r, axis=-1).mean()), 4),
    }


def geometry_corr(got: np.ndarray, ref: np.ndarray) -> float | None:
    """Pearson correlation of upper-triangular pairwise cosine similarities (rotation-invariant!)."""
    if got.shape[0] < 3:
        return None
    gn = got / np.maximum(np.linalg.norm(got, axis=-1, keepdims=True), 1e-12)
    rn = ref / np.maximum(np.linalg.norm(ref, axis=-1, keepdims=True), 1e-12)
    sg = gn @ gn.T
    sr = rn @ rn.T
    iu = np.triu_indices(got.shape[0], k=1)
    a, b = sg[iu], sr[iu]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["nf4_gpu", "int8_auto", "bf16_cpu"])
    ap.add_argument("--skip_gen", action="store_true")
    args = ap.parse_args()

    out = {"vector_comparisons": {}, "quant_vs_bf16": {}, "animation_comparisons": []}
    for mode in args.modes:
        mdir = EXP / "embeddings" / mode
        if not mdir.exists():
            continue
        res = {"captions": {}, "rigs": {}}
        for p in sorted((mdir / "demos").glob("*_text_emb_*.npy")):
            demo, idx_str = p.stem.split("_text_emb_")
            ref_p = TOPX_REPO / "demo" / demo / f"text_emb_{idx_str}.npy"
            if ref_p.exists():
                res["captions"][p.stem] = vec_stats(np.load(p), np.load(ref_p))
        for p in sorted((mdir / "demos").glob("*_joint_sem.npy")):
            demo = p.stem.replace("_joint_sem", "")
            ref_p = TOPX_REPO / "demo" / demo / "joint_sem.npy"
            if ref_p.exists():
                gv, rv = np.load(p), np.load(ref_p)
                st = vec_stats(gv, rv)
                st["pairwise_sim_corr"] = geometry_corr(gv, rv)
                res["rigs"][demo] = st
        out["vector_comparisons"][mode] = res
        print(f"\n=== Vector comparison vs OFFICIAL precomputed: mode={mode} ===")
        for k, v in res["captions"].items():
            print(f"  cap {k:26s}: cos={v['cosine_mean']:.6f} rel_l2={v['rel_l2_mean']:.5f} max_abs={v['max_abs']:.5f}")
        for k, v in res["rigs"].items():
            print(f"  rig {k:26s}: cos_mean={v['cosine_mean']:.6f} rel_l2={v['rel_l2_mean']:.5f} pair_r={v.get('pairwise_sim_corr')} norm={v['norm_got_mean']:.2f}/{v['norm_ref_mean']:.2f}")

        # Cross-caption pairwise cosine correlation (rotation-invariant check across demos)
        cg, cr = [], []
        for k in sorted(res["captions"].keys()):
            demo, idx_str = k.split("_text_emb_")
            cg.append(np.load(mdir / "demos" / f"{k}.npy").reshape(-1))
            cr.append(np.load(TOPX_REPO / "demo" / demo / f"text_emb_{idx_str}.npy").reshape(-1))
        if len(cg) >= 3:
            res["captions_pairwise_sim_corr"] = geometry_corr(np.stack(cg), np.stack(cr))
            print(f"  [Geometry] caption pairwise_sim_corr (got vs official) = {res['captions_pairwise_sim_corr']}")

    # Quantized vs local bf16 reference
    bf_dir = EXP / "embeddings/bf16_cpu"
    if bf_dir.exists():
        for mode in args.modes:
            if mode == "bf16_cpu":
                continue
            mdir = EXP / "embeddings" / mode
            if not mdir.exists():
                continue
            qres = {}
            for p in sorted(bf_dir.rglob("*.npy")):
                rel = p.relative_to(bf_dir)
                qp = mdir / rel
                if qp.exists():
                    qres[rel.as_posix()] = vec_stats(np.load(qp), np.load(p))
            out["quant_vs_bf16"][mode] = qres

    # Fixed-seed animation diff on viking_worker prompt 1 & 2 (seed=17)
    if not args.skip_gen:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model, ca, _ = load_model(str(CKPT), device)
        rig = rig_from_npz(TOPX_REPO / "demo/viking_worker/skeleton.npz", reconvention=False)
        ref_t = np.load(TOPX_REPO / "demo/viking_worker/text_emb_1.npy").astype(np.float32)
        ref_j = np.load(TOPX_REPO / "demo/viking_worker/joint_sem.npy").astype(np.float32)
        _, dec_ref = generate(model, ca, rig, ref_t, ref_j, 68, 17, 50, 2.0, device)
        for mode in args.modes:
            mdir = EXP / "embeddings" / mode / "demos"
            tp, jp = mdir / "viking_worker_text_emb_1.npy", mdir / "viking_worker_joint_sem.npy"
            if not (tp.exists() and jp.exists()):
                continue
            _, dec_got = generate(model, ca, rig, np.load(tp).astype(np.float32), np.load(jp).astype(np.float32), 68, 17, 50, 2.0, device)
            fk_rms = float(np.sqrt(np.mean(np.sum((dec_got["positions_fk"] - dec_ref["positions_fk"]) ** 2, axis=-1)))) / rig["s_rig"]
            fk_max = float(np.max(np.linalg.norm(dec_got["positions_fk"] - dec_ref["positions_fk"], axis=-1))) / rig["s_rig"]
            row = {"demo": "viking_worker_1", "mode": mode, "seed": 17, "fk_rms_over_srig": round(fk_rms, 5), "fk_max_over_srig": round(fk_max, 5)}
            out["animation_comparisons"].append(row)
            print(f"  [Anim] viking_worker_1 ({mode} vs official): fk_rms/s={fk_rms:.5f} fk_max/s={fk_max:.5f}")

    out_p = EXP / "metrics/embedding_verification.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
