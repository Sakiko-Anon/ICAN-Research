#!/usr/bin/env python3
"""Run X-Bot 52 native text-driven tests (6 base + L/R swap + fast/slow + 'An object' controls)
AND 4-group semantic ablation (A/B/C/D: cached vs native joint_sem x zero vs full text_emb).
Run in `topx` conda env after embeddings are generated.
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
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
CKPT = ROOT / "topx/models/topx.pt"
sys.path.insert(0, str(TOPX_REPO))
sys.path.insert(0, str(PREV_SCRIPTS))

from box2topx_adapter import export_animation, load_xbot52_rig, sample_conditioned, decode_motion  # noqa: E402
from scripts.generate import load_model  # noqa: E402

NATIVE_PROMPTS = [
    # Task spec 6 ("A humanoid ...")
    "xbot_idle_hum",
    "xbot_left_arm_raise_hum",
    "xbot_left_elbow_bend_hum",
    "xbot_left_arm_compound_hum",
    "xbot_right_leg_knee_hum",
    "xbot_dual_arms_opp_hum",
    # L/R swap & speed controls ("A humanoid ...")
    "xbot_right_arm_raise_hum",
    "xbot_left_leg_knee_hum",
    "xbot_left_arm_fast_hum",
    "xbot_left_arm_slow_hum",
    # Official training phrasing ("An object ...")
    "xbot_idle_obj",
    "xbot_left_arm_raise_obj",
    "xbot_right_arm_raise_obj",
    "xbot_left_elbow_bend_obj",
    "xbot_left_arm_compound_obj",
    "xbot_right_leg_knee_obj",
    "xbot_dual_arms_opp_obj",
    "xbot_left_arm_fast_obj",
    "xbot_left_arm_slow_obj",
]

ABLATION_PROMPTS = [
    "xbot_left_arm_raise_obj",
    "xbot_right_arm_raise_obj",
    "xbot_right_leg_knee_obj",
    "xbot_idle_obj",
]


def motion_diagnostics(pos_fk: np.ndarray, names: list[str], fps: float = 30.0) -> dict:
    """Objective per-limb displacement & peak speed diagnostics (for L/R & fast/slow checking)."""
    rel = pos_fk - pos_fk[:, 0:1]
    disp = np.linalg.norm(rel - rel[0:1], axis=-1)  # [T, J]
    spd = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * fps  # [T-1, J]

    def grp(jnames):
        idx = [names.index(f"mixamorig:{n}") for n in jnames]
        return round(float(disp[:, idx].max()), 4), round(float(disp[:, idx].mean()), 4), round(float(spd[:, idx].max()), 3)

    la = grp(["LeftArm", "LeftForeArm", "LeftHand"])
    ra = grp(["RightArm", "RightForeArm", "RightHand"])
    ll = grp(["LeftUpLeg", "LeftLeg", "LeftFoot"])
    rl = grp(["RightUpLeg", "RightLeg", "RightFoot"])
    root_move = round(float(np.linalg.norm(pos_fk[:, 0] - pos_fk[0:1, 0], axis=-1).max()), 4)
    return {
        "left_arm_max_disp": la[0], "left_arm_mean_disp": la[1], "left_arm_max_spd": la[2],
        "right_arm_max_disp": ra[0], "right_arm_mean_disp": ra[1], "right_arm_max_spd": ra[2],
        "left_leg_max_disp": ll[0], "left_leg_mean_disp": ll[1], "left_leg_max_spd": ll[2],
        "right_leg_max_disp": rl[0], "right_leg_mean_disp": rl[1], "right_leg_max_spd": rl[2],
        "root_max_disp": root_move,
        "all_max_disp": round(float(disp.max()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_mode", default="nf4_gpu", help="Subdir under embeddings/ holding cached LLM2Vec outputs")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--cfg_text", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rig, cached_jsem, zero_text = load_xbot52_rig()
    emb_dir = EXP / "embeddings" / args.emb_mode
    native_jsem = np.load(emb_dir / "rigs/xbot52_joint_sem.npy").astype(np.float32)
    names = rig["joint_names"]
    model, ca, _ = load_model(str(CKPT), device)

    # 1) Native text-driven tests (Group D: native joint_sem + full text_emb, cfg_text=2.0)
    native_rows = []
    out_native = EXP / "runs/native_text"
    print(f"=== Native X-Bot 52 Text-Driven Tests (emb_mode={args.emb_mode}, cfg={args.cfg_text}, seeds 42,43) ===")
    for pkey in NATIVE_PROMPTS:
        temb = np.load(emb_dir / f"captions/{pkey}.npy").astype(np.float32)
        for seed in (42, 43):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            seg, meta = sample_conditioned(model, ca, rig, temb, native_jsem, args.frames, seed=seed, steps=args.steps, cfg_text=args.cfg_text, device=device)
            dt = time.perf_counter() - t0
            vram = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            dec = decode_motion(seg, rig)
            gap = round(float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])) / rig["s_rig"]), 4)
            diag = motion_diagnostics(dec["positions_fk"], names)
            row = {"prompt_key": pkey, "seed": seed, "cfg_text": args.cfg_text, "elapsed_s": round(dt, 2), "peak_vram_mb": vram, "dir_fk_max_over_srig": gap, **diag}
            native_rows.append(row)
            export_animation(out_native / f"{pkey}_s{seed}.npz", rig, dec, {**meta, "prompt_key": pkey})
            print(f"  {pkey:28s} s{seed}: LA={diag['left_arm_max_disp']:.3f} RA={diag['right_arm_max_disp']:.3f} LL={diag['left_leg_max_disp']:.3f} RL={diag['right_leg_max_disp']:.3f} gap={gap:.4f} t={dt:.1f}s")
    (EXP / "metrics/native_text_tests.json").write_text(json.dumps(native_rows, indent=2, ensure_ascii=False))

    # 2) 4-group Semantic Ablation (A/B/C/D) — identical initial noise & cfg_text!
    #    Test BOTH cfg_text=1.0 (strict single-factor isolation: A/C zero vs B/D full text)
    #    and cfg_text=2.0 (official inference default for B/D).
    abl_rows = []
    out_abl = EXP / "runs/semantic_ablation"
    print("\n=== 4-Group Semantic Ablation (A/B/C/D) ===")
    for pkey in ABLATION_PROMPTS:
        temb = np.load(emb_dir / f"captions/{pkey}.npy").astype(np.float32)
        for cfg in (1.0, 2.0):
            groups = [
                ("A_cached_zero", cached_jsem, zero_text, 1.0),
                ("B_cached_text", cached_jsem, temb, cfg),
                ("C_native_zero", native_jsem, zero_text, 1.0),
                ("D_native_text", native_jsem, temb, cfg),
            ]
            # For cfg=2.0 skip redundant A/C re-runs
            if cfg == 2.0:
                groups = [g for g in groups if g[0] in ("B_cached_text", "D_native_text")]
            for gname, jsem, tvec, gcfg in groups:
                for seed in (42, 43):
                    seg, meta = sample_conditioned(model, ca, rig, tvec, jsem, args.frames, seed=seed, steps=args.steps, cfg_text=gcfg, device=device)
                    dec = decode_motion(seg, rig)
                    gap = round(float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])) / rig["s_rig"]), 4)
                    diag = motion_diagnostics(dec["positions_fk"], names)
                    row = {"prompt_key": pkey, "group": gname, "cfg_text": gcfg, "seed": seed, "dir_fk_max_over_srig": gap, **diag}
                    abl_rows.append(row)
                    if seed == 42 and (cfg == 1.0 or pkey in ("xbot_left_arm_raise_obj", "xbot_right_arm_raise_obj")):
                        ctag = f"cfg{int(gcfg)}"
                        export_animation(out_abl / f"{pkey}_{gname}_{ctag}_s42.npz", rig, dec, meta)
                    print(f"  {pkey:26s} {gname:14s} cfg={gcfg:.1f} s{seed}: LA={diag['left_arm_max_disp']:.3f} RA={diag['right_arm_max_disp']:.3f} RL={diag['right_leg_max_disp']:.3f} all={diag['all_max_disp']:.3f}")
    (EXP / "metrics/semantic_ablation.json").write_text(json.dumps(abl_rows, indent=2, ensure_ascii=False))
    print(f"\nSaved native_text_tests.json & semantic_ablation.json")


if __name__ == "__main__":
    main()
