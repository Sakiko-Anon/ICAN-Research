#!/usr/bin/env python3
"""Stage 5: Box2TopX motion completion retest with vs without full LLM2Vec semantic encoding.

Strictly reuses:
  - Simple_Test (6 clips, win60 M5 proxy) & D3_test (N07-N12 held-out, seeds 42,43)
  - K3_9, G2_20, G3_30 conditions and exact metrics from common_refinement.py
  - Zero hidden-frame leakage: Simple_Test prompts describe ONLY clip action label (no hidden stats!)
  - Compares T3 / T4+R5 (old cached joint_sem + zero text) vs T3 / T4+R5 (native joint_sem + full text)
    alongside reused B1 SLERP / B2 PCHIP baselines.
"""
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
PREV_SCRIPTS = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
UNI_SCRIPTS = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
CKPT = ROOT / "topx/models/topx.pt"
sys.path.insert(0, str(TOPX_REPO))
sys.path.insert(0, str(PREV_SCRIPTS))
sys.path.insert(0, str(UNI_SCRIPTS))

from box2topx_adapter import (  # noqa: E402
    build_condition_mask,
    build_zero_leakage_interp,
    decode_motion,
    encode_motion,
    export_animation,
    load_xbot52_rig,
    sample_conditioned,
)
from common_refinement import (  # noqa: E402
    eval_refinement_metrics,
    kinematic_correct_r5,
    make_gap_observed_indices,
    make_keyframe_indices,
)
from scripts.generate import load_model  # noqa: E402

D2_MAP = {
    "standing-idle": "xbot_idle_obj",
    "standing-lifting_arm": "xbot_left_arm_raise_obj",
    "standing-bending_elbow": "xbot_left_elbow_bend_obj",
    "standing-arm-elbow": "xbot_left_arm_compound_obj",
    "standing-leg-knee": "xbot_right_leg_knee_obj",
    "tpose-arms": "xbot_dual_arms_opp_obj",
}
D3_MAP = {
    "N07_run": "d3_N07_run",
    "N08_walk_turn": "d3_N08_walk_turn",
    "N09_squat_hold": "d3_N09_squat_hold",
    "N10_jump_forward": "d3_N10_jump_forward",
    "N11_wave_left": "d3_N11_wave_left",
    "N12_punch_kick": "d3_N12_punch_kick",
}
D2_DIR = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/animations"
D3_DIR = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/inputs/natural_motion"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_mode", default="nf4_gpu")
    ap.add_argument("--cfg_text", type=float, default=2.0)
    ap.add_argument("--t_start", type=float, default=0.75)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rig, cached_jsem, zero_text = load_xbot52_rig()
    emb_dir = EXP / "embeddings" / args.emb_mode
    native_jsem = np.load(emb_dir / "rigs/xbot52_joint_sem.npy").astype(np.float32)
    names, parents, offsets = rig["joint_names"], rig["parents"], rig["tpos_offsets"]
    model, ca, _ = load_model(str(CKPT), device)

    kf9 = make_keyframe_indices(9, 60)
    obs20, lo20, hi20 = make_gap_observed_indices(20, 60)
    obs30, lo30, hi30 = make_gap_observed_indices(30, 60)
    conds = [("K3_9", kf9, None), ("G2_20", obs20, (lo20, hi20)), ("G3_30", obs30, (lo30, hi30))]

    all_clips = [(k, "D2_real_m5_proxy", v) for k, v in D2_MAP.items()] + [(k, "D3_test", v) for k, v in D3_MAP.items()]
    results = {}
    out_dir = EXP / "runs/box2topx_semantic_retest"
    for cname, ds, pkey in all_clips:
        zp = (D2_DIR / cname / "M5_direct_ik_win60/motion.npz") if ds.startswith("D2") else (D3_DIR / f"{cname}.npz")
        z = np.load(zp, allow_pickle=True)
        rpos = z["global_positions"][:60].astype(np.float64)
        rquat = z["local_rotations"][:60].astype(np.float64)
        temb = np.load(emb_dir / f"captions/{pkey}.npy").astype(np.float32)

        for clabel, obs_f, gb in conds:
            om = np.zeros((60, 52), dtype=bool)
            om[obs_f, :] = True
            obs_r = np.full((60, 3), np.nan, dtype=np.float64)
            obs_q = np.full((60, 52, 4), np.nan, dtype=np.float64)
            obs_r[obs_f] = rpos[obs_f, 0]
            obs_q[obs_f] = rquat[obs_f]
            ir_sl, iq_sl = build_zero_leakage_interp(obs_r, obs_q, om, mode="slerp")
            ir, iq = build_zero_leakage_interp(obs_r, obs_q, om, mode="pchip")
            # Record deterministic baselines on identical observed frames & evaluation code
            from common_refinement import fk_52  # noqa: E402
            p_sl = fk_52(iq_sl, ir_sl, offsets, parents)
            p_pc = fk_52(iq, ir, offsets, parents)
            for bl_name, bp, bq in [("B1_SLERP", p_sl, iq_sl), ("B2_PCHIP", p_pc, iq)]:
                bm = eval_refinement_metrics(bp, bq, rpos, rquat, parents, names, obs_f, gap_bounds=gb, fps=30.0)
                bm.update({"dataset": ds, "clip": cname, "condition": clabel, "method": bl_name, "seed": 0, "elapsed_s": 0.0, "peak_vram_mb": 0.0, "direct_minus_fk_rms_bu": 0.0})
                results[f"{cname}|{clabel}|{bl_name}|s0"] = bm
            enc_init = encode_motion(ir, iq, rig)
            cm = build_condition_mask(om, channels="pos_rot_root", lock_vel_on_contiguous=False)

            for sem_tag, jsem, tvec, cfg in [
                ("no_sem", cached_jsem, zero_text, 1.0),
                ("full_sem", native_jsem, temb, args.cfg_text),
            ]:
                for mtag, ts_val in [("T3", 0.0), ("T4", args.t_start)]:
                    for seed in (42, 43):
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter()
                        seg, meta = sample_conditioned(
                            model, ca, rig, tvec, jsem, 60,
                            seed=seed, steps=args.steps, cfg_text=cfg,
                            cond_norm=enc_init["norm"], cond_mask=cm,
                            init_norm=(enc_init["norm"] if ts_val > 0 else None),
                            t_start=ts_val, device=device,
                        )
                        dt = time.perf_counter() - t0
                        vram = round(torch.cuda.max_memory_allocated() / 1e6, 1)
                        dec = decode_motion(seg, rig, origin_xz=enc_init["origin_xz"], ground_shift_y=enc_init["ground_shift_y"])
                        if ts_val > 0:
                            r5_p, r5_q = kinematic_correct_r5(dec["local_quat_wxyz"], dec["positions_fk"][:, 0], iq, ir, obs_f, offsets, parents, blend_k=3, smooth_win=5)
                            m = eval_refinement_metrics(r5_p, r5_q, rpos, rquat, parents, names, obs_f, gap_bounds=gb, fps=30.0)
                            ml = f"{mtag}_R5_{sem_tag}"
                        else:
                            m = eval_refinement_metrics(dec["positions_fk"], dec["local_quat_wxyz"], rpos, rquat, parents, names, obs_f, gap_bounds=gb, fps=30.0)
                            ml = f"{mtag}_{sem_tag}"
                        m.update({"dataset": ds, "clip": cname, "condition": clabel, "method": ml, "seed": seed, "elapsed_s": round(dt, 3), "peak_vram_mb": vram, "direct_minus_fk_rms_bu": round(float(np.sqrt(np.mean(np.sum((dec["positions_direct"] - dec["positions_fk"]) ** 2, axis=-1)))), 6)})
                        results[f"{cname}|{clabel}|{ml}|s{seed}"] = m
                        if seed == 42 and cname in ("N07_run", "N12_punch_kick", "standing-lifting_arm", "standing-idle"):
                            if ts_val > 0:
                                dec_save = {**dec, "positions_fk": r5_p, "local_quat_wxyz": r5_q}
                                export_animation(out_dir / f"{cname}_{clabel}_{ml}_s42.npz", rig, dec_save, meta)
                                export_animation(out_dir / f"{cname}_{clabel}_{mtag}_raw_{sem_tag}_s42.npz", rig, dec, meta)
                            else:
                                export_animation(out_dir / f"{cname}_{clabel}_{ml}_s42.npz", rig, dec, meta)
        print(f"  done {cname} ({len(results)} keys)", flush=True)
    out_p = EXP / "metrics/box2topx_semantic_retest.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
