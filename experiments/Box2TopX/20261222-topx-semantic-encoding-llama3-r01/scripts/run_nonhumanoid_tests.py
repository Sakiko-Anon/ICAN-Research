#!/usr/bin/env python3
"""Run non-humanoid (Sheep & Bird) native text-driven tests using their own auto-generated joint_sem."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
CKPT = ROOT / "topx/models/topx.pt"
sys.path.insert(0, str(TOPX_REPO))

from scripts.generate import generate, load_model, rig_from_npz, write_bvh  # noqa: E402

TESTS = [
    ("sheep", ["sheep_walk", "sheep_jump", "sheep_lower_head", "sheep_walk_sp"]),
    ("bird", ["bird_walk", "bird_jump", "bird_lower_head", "bird_flap"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_mode", default="nf4_gpu")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--cfg_text", type=float, default=2.0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, ca, _ = load_model(str(CKPT), device)
    emb_dir = EXP / "embeddings" / args.emb_mode
    rows = []

    for label, pkeys in TESTS:
        rig = rig_from_npz(EXP / f"embeddings/rigs/{label}_rig.npz", reconvention=False)
        jsem = np.load(emb_dir / f"rigs/{label}_joint_sem.npy").astype(np.float32)
        out_dir = EXP / "runs/nonhumanoid" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for pkey in pkeys:
            temb = np.load(emb_dir / f"captions/{pkey}.npy").astype(np.float32)
            for seed in (42, 43):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                seg, dec = generate(model, ca, rig, temb, jsem, args.frames, seed, 50, args.cfg_text, device)
                dt = time.perf_counter() - t0
                vram = round(torch.cuda.max_memory_allocated() / 1e6, 1)
                gap = round(float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])) / rig["s_rig"]), 4)
                bvh_p = out_dir / f"{pkey}_s{seed}.bvh"
                bvh_err = write_bvh(bvh_p, rig, dec)
                np.savez(out_dir / f"{pkey}_s{seed}.npz", positions_direct=dec["positions_direct"], positions_fk=dec["positions_fk"], rest_delta_rotations=dec["rest_delta"], parents=rig["parents"], P_rest=rig["P_rest_global"], joint_names=np.array(rig["joint_names"]), fps=np.array(30))
                row = {"rig": label, "prompt_key": pkey, "seed": seed, "elapsed_s": round(dt, 2), "peak_vram_mb": vram, "dir_fk_max_over_srig": gap, "bvh_fk_err": bvh_err, "degenerate_6d": int(np.asarray(dec["degenerate_6d"]).sum())}
                rows.append(row)
                print(f"  {label:6s} {pkey:18s} s{seed}: |dir-fk|/s={gap:.4f} bvh_err={bvh_err:.1e} deg6d={row['degenerate_6d']} t={dt:.1f}s")
    out_p = EXP / "metrics/nonhumanoid_tests.json"
    out_p.write_text(json.dumps(rows, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
