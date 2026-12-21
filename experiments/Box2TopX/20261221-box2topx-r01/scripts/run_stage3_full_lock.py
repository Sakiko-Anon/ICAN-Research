"""Stage 3 GPU verification: S01-S08 full-condition lock (seed invariance + exact decode) & T1 native X-Bot test."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
SCRIPT_DIR = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ROOT / "topx/TopX-OOD-Code"))

from box2topx_adapter import (  # noqa: E402
    build_condition_mask,
    decode_motion,
    encode_motion,
    export_animation,
    load_xbot52_rig,
    quat_geodesic_deg,
    sample_conditioned,
)
from scripts.generate import load_model  # noqa: E402

CKPT = ROOT / "topx/models/topx.pt"
OUT = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"
SYN_DIR = ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rig, joint_sem, zero_text = load_xbot52_rig()
    t0 = time.perf_counter()
    model, ca, ck = load_model(str(CKPT), device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded TopX checkpoint ({n_params/1e6:.2f}M params) in {time.perf_counter()-t0:.2f}s; config={ca}")
    (OUT / "metrics/topx_checkpoint_config.json").write_text(json.dumps({
        "n_params": int(n_params),
        "config": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ca.items()},
    }, indent=2))

    # 1) Full-condition lock verification on S01-S08 (seeds 42, 43)
    print("\n=== Stage 3c: Full-Condition Lock on S01-S08 (seeds 42, 43) ===")
    lock_rows = []
    all_pass = True
    for p in sorted(SYN_DIR.glob("S*.npz")):
        z = np.load(p, allow_pickle=True)
        gt_pos = z["gt_global_positions"].astype(np.float64)
        gt_quat = z["gt_local_rotations"].astype(np.float64)
        T, J = gt_pos.shape[:2]
        enc = encode_motion(gt_pos[:, 0], gt_quat, rig)
        obs_mask = np.ones((T, J), dtype=bool)
        cm = build_condition_mask(obs_mask, channels="full")

        segs = {}
        for seed in (42, 43):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            seg, meta = sample_conditioned(
                model, ca, rig, zero_text, joint_sem, T,
                seed=seed, steps=50, cfg_text=1.0,
                cond_norm=enc["norm"], cond_mask=cm, device=device,
            )
            dt = time.perf_counter() - ts
            vram = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            dec = decode_motion(seg, rig, origin_xz=enc["origin_xz"], ground_shift_y=enc["ground_shift_y"])
            fk_rms = float(np.sqrt(np.mean((dec["positions_fk"] - gt_pos) ** 2)))
            dir_fk = float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])))
            rot_max = float(np.max(quat_geodesic_deg(dec["local_quat_wxyz"], gt_quat)))
            segs[seed] = seg
            if seed == 42:
                export_animation(OUT / "runs/full_lock" / f"{p.stem}_s42.npz", rig, dec, meta)
            ok = (fk_rms < 1e-4) and (rot_max < 0.1) and (dir_fk < 1e-4)
            all_pass = all_pass and ok
            lock_rows.append({
                "clip": p.stem, "seed": seed, "fk_rms_BU": fk_rms,
                "direct_minus_fk_max_BU": dir_fk, "rot_max_deg": rot_max,
                "degenerate_6d": int(dec["degenerate_6d"].sum()),
                "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram, 1), "pass": ok,
            })
        seed_diff = float(np.max(np.abs(segs[42] - segs[43])))
        all_pass = all_pass and (seed_diff == 0.0)
        print(f"  {p.stem:30s} fk_rms={lock_rows[-1]['fk_rms_BU']:.2e} dir-fk={lock_rows[-1]['direct_minus_fk_max_BU']:.2e} rot={lock_rows[-1]['rot_max_deg']:.4f}° seed_diff={seed_diff:.2e} vram={lock_rows[-1]['peak_vram_mb']:.0f}MB t={lock_rows[-1]['elapsed_s']:.2f}s PASS={lock_rows[-1]['pass']}")

    # 2) T1 native text-to-motion sanity test on X-Bot 52 (NO custom mask, official sample path)
    print("\n=== Stage 3d: T1 Official Native Generation on X-Bot 52 ===")
    native_prompts = [
        ("zero_text_uncond", zero_text, 1.0),
        ("viking_crouch_fall", np.load(ROOT / "topx/TopX-OOD-Code/demo/viking_worker/text_emb_2.npy").astype(np.float32), 2.0),
        ("crawling_swim", np.load(ROOT / "topx/TopX-OOD-Code/demo/crawling_human/text_emb_1.npy").astype(np.float32), 2.0),
    ]
    native_rows = []
    for pname, temb, cfg in native_prompts:
        for seed in (42, 43):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            seg, meta = sample_conditioned(
                model, ca, rig, temb, joint_sem, 60,
                seed=seed, steps=50, cfg_text=cfg, device=device,
            )
            dt = time.perf_counter() - ts
            vram = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            dec = decode_motion(seg, rig)
            gap = float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])) / rig["s_rig"])
            gap_rms = float(np.sqrt(np.mean((dec["positions_direct"] - dec["positions_fk"]) ** 2)))
            export_animation(OUT / "runs/T1_native_xbot52" / f"{pname}_s{seed}.npz", rig, dec, meta)
            row = {
                "prompt": pname, "seed": seed, "cfg_text": cfg,
                "is_official_native": meta["is_official_native"],
                "direct_minus_fk_max_over_srig": round(gap, 4),
                "direct_minus_fk_rms_BU": round(gap_rms, 4),
                "degenerate_6d": int(dec["degenerate_6d"].sum()),
                "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram, 1),
            }
            native_rows.append(row)
            print(f"  T1 {pname:20s} s{seed} |dir-fk|/s={gap:.4f} rms={gap_rms:.4f} deg6d={row['degenerate_6d']} t={dt:.2f}s vram={vram:.0f}MB")

    out_p = OUT / "metrics/stage3_full_lock_and_T1.json"
    out_p.write_text(json.dumps({"all_pass": all_pass, "full_lock": lock_rows, "T1_native_xbot52": native_rows}, indent=2))
    print(f"\nSaved {out_p} (all_pass={all_pass})")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
