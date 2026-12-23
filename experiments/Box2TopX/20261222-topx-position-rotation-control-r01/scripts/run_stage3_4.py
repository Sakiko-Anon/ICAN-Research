#!/usr/bin/env python3
"""Stage 3 & Stage 4: Position vs Rotation condition ablations (C0-C6) and
recovery method comparisons (B1_IK, B2_IK_SLERP, B3_IK_PCHIP, T3_TopX_Pure,
T4_TopX_Guided, T4_R5, plus ISOLATED posthoc_fk_proj).

Design notes:
  - Strictly ZERO hidden-frame / GT-rotation leakage (verified by Stage 2 unit tests).
  - Reuses frozen TopX parameters (`steps=50, cfg_text=2.0, t_start=0.75`) and
    official reproduced Llama-3 `nf4_gpu` embeddings (`xbot52_joint_sem.npy` + captions).
  - Always logs `direct_pos_rms`, `fk_pos_rms`, `direct_minus_fk_rms`, `obs_*`, `unobs_*`,
    `rot_err_deg`, `swing_err_deg`, `twist_err_deg`, `root_drift_*`, `bone_len_max_err`,
    `inactive_motion_rms`, `jerk_p95`, `boundary_jump`, `elapsed_s`, `peak_vram_mb`.
  - Saves `EXPERIMENT_MATRIX.csv`, per-run JSON/NPZ (for representative clips), and summary JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
PREV_TOPX_SCRIPTS = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
UNI_SCRIPTS = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-position-rotation-control-r01"
LLAMA3_EMB = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/embeddings/nf4_gpu"
CKPT = ROOT / "topx/models/topx.pt"

sys.path.insert(0, str(TOPX_REPO))
sys.path.insert(0, str(PREV_TOPX_SCRIPTS))
sys.path.insert(0, str(UNI_SCRIPTS))
sys.path.insert(0, str(EXP / "scripts"))

from box2topx_adapter import (  # noqa: E402
    XBOT_LEFT_ARM,
    XBOT_LEFT_LEG,
    XBOT_RIGHT_ARM,
    XBOT_RIGHT_LEG,
    decode_motion,
    encode_motion,
    export_animation,
    fk_xbot,
    load_xbot52_rig,
    sample_conditioned,
)
from common_refinement import (  # noqa: E402
    kinematic_correct_r5,
    make_gap_observed_indices,
    make_keyframe_indices,
)
from pos_rot_control_lib import (  # noqa: E402
    FOREARM_L,
    HAND_L,
    build_decoupled_condition,
    build_two_bone_ccd_posthoc,
    eval_pos_rot_metrics,
)
from scripts.generate import load_model  # noqa: E402

# Caption mapping (reusing Llama-3 nf4_gpu embeddings + newly encoded N01-N06 / S08-S10)
CLIP_CFG = {
    # D1 Synthetic (S01-S10)
    "S01_tpose_idle": ("synthetic", "llama3", "xbot_idle_hum", XBOT_LEFT_ARM + XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, None),
    "S02_standing_idle": ("synthetic", "llama3", "xbot_idle_hum", XBOT_LEFT_ARM + XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, None),
    "S03_left_arm_raise": ("synthetic", "llama3", "xbot_left_arm_raise_hum", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, None),
    "S04_left_elbow_bend": ("synthetic", "llama3", "xbot_left_elbow_bend_hum", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(FOREARM_L, HAND_L)]),
    "S05_left_arm_elbow_compound": ("synthetic", "llama3", "xbot_left_arm_compound_hum", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(FOREARM_L, HAND_L)]),
    "S06_right_leg_knee": ("synthetic", "llama3", "xbot_right_leg_knee_hum", XBOT_LEFT_ARM + XBOT_RIGHT_ARM + XBOT_LEFT_LEG, None),
    "S07_tpose_dual_arms_opposite": ("synthetic", "llama3", "xbot_dual_arms_opp_hum", XBOT_LEFT_LEG + XBOT_RIGHT_LEG, None),
    "S08_root_translate_yaw": ("synthetic", "new", "s08_root_translate_yaw", None, None),
    "S09_forearm_axial_twist": ("synthetic", "new", "s09_forearm_axial_twist", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(FOREARM_L, HAND_L)]),
    "S10_wrist_roll": ("synthetic", "new", "s10_wrist_roll", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(HAND_L, 32)]),
    # D3 Dev (N01-N06)
    "N01_walk": ("d3", "new", "d3_N01_walk", None, [(FOREARM_L, HAND_L)]),
    "N02_squat": ("d3", "new", "d3_N02_squat", None, None),
    "N03_jump": ("d3", "new", "d3_N03_jump", None, None),
    "N04_wave": ("d3", "new", "d3_N04_wave", XBOT_LEFT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, None),
    "N05_turn": ("d3", "new", "d3_N05_turn", None, None),
    "N06_arm_swing_step": ("d3", "new", "d3_N06_arm_swing_step", None, None),
    # D3 Held-out Test (N07-N12)
    "N07_run": ("d3", "llama3", "d3_N07_run", None, None),
    "N08_walk_turn": ("d3", "llama3", "d3_N08_walk_turn", None, None),
    "N09_squat_hold": ("d3", "llama3", "d3_N09_squat_hold", None, None),
    "N10_jump_forward": ("d3", "llama3", "d3_N10_jump_forward", None, None),
    "N11_wave_left": ("d3", "llama3", "d3_N11_wave_left", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(FOREARM_L, HAND_L)]),
    "N12_punch_kick": ("d3", "llama3", "d3_N12_punch_kick", None, None),
}

# Focused, scientifically complete matrix (exact frozen params; full coverage of C0-C6, S01-S10, N01/03/04 dev, ALL N07-N12 test!)
def build_plan(split_arg: str) -> list[dict]:
    jobs = []
    if split_arg in ("synthetic", "all"):
        # Upper-bound C1 on ALL 10 synthetic clips (deterministic full lock; seed 42)
        for c in ["S01_tpose_idle", "S02_standing_idle", "S03_left_arm_raise", "S04_left_elbow_bend",
                  "S05_left_arm_elbow_compound", "S06_right_leg_knee", "S07_tpose_dual_arms_opposite",
                  "S08_root_translate_yaw", "S09_forearm_axial_twist", "S10_wrist_roll"]:
            jobs.append({"clip": c, "density": "dense60", "cond_id": "C1", "seeds": [42], "run_gpu": True,
                         "save_anim": (c in ("S03_left_arm_raise", "S09_forearm_axial_twist"))})
        # Full C0, C2, C3, C3_root, C4, C5, C6 on 5 core synthetic clips (S02, S03, S06, S08, S09) + S10 (C2/C3/C5)
        for c in ["S02_standing_idle", "S03_left_arm_raise", "S06_right_leg_knee", "S08_root_translate_yaw", "S09_forearm_axial_twist"]:
            jobs.append({"clip": c, "density": "dense60", "cond_id": "C0", "seeds": [42], "run_gpu": True, "save_anim": False})
            for cid in ("C2", "C3", "C3_root", "C4", "C5", "C6"):
                seeds = [42, 43] if c in ("S03_left_arm_raise", "S09_forearm_axial_twist") and cid in ("C2", "C3", "C5") else [42]
                save_a = (c in ("S03_left_arm_raise", "S09_forearm_axial_twist") and cid in ("C2", "C3", "C5"))
                jobs.append({"clip": c, "density": "dense60", "cond_id": cid, "seeds": seeds, "run_gpu": True, "save_anim": save_a})
        for cid in ("C2", "C3", "C5"):
            jobs.append({"clip": "S10_wrist_roll", "density": "dense60", "cond_id": cid, "seeds": [42, 43] if cid == "C2" else [42], "run_gpu": True, "save_anim": (cid == "C2")})

    if split_arg in ("dev", "all"):
        # D3 Dev (N01_walk, N03_jump, N04_wave) — Dense60 C2, C3, C3_root, C4, C5, C6 + K3_9/G2_20 on C2, C5
        for c in ["N01_walk", "N03_jump", "N04_wave"]:
            for cid in ("C2", "C3", "C3_root", "C4", "C5", "C6"):
                jobs.append({"clip": c, "density": "dense60", "cond_id": cid, "seeds": [42], "run_gpu": True,
                             "save_anim": (c == "N01_walk" and cid in ("C2", "C3_root", "C5"))})
            for dens in ("K3_9", "G2_20"):
                for cid in ("C2", "C5"):
                    jobs.append({"clip": c, "density": dens, "cond_id": cid, "seeds": [42], "run_gpu": True, "save_anim": False})

    if split_arg in ("test", "all"):
        # D3 Held-out Test (ALL 6 unseen clips N07-N12!)
        test_clips = ["N07_run", "N08_walk_turn", "N09_squat_hold", "N10_jump_forward", "N11_wave_left", "N12_punch_kick"]
        for c in test_clips:
            jobs.append({"clip": c, "density": "dense60", "cond_id": "C1", "seeds": [42], "run_gpu": True, "save_anim": False})
            for cid in ("C2", "C3", "C3_root", "C4", "C5", "C6"):
                seeds = [42, 43] if c in ("N08_walk_turn", "N11_wave_left") else [42]
                save_a = (c in ("N08_walk_turn", "N11_wave_left") and cid in ("C2", "C3", "C3_root", "C4", "C5", "C6"))
                jobs.append({"clip": c, "density": "dense60", "cond_id": cid, "seeds": seeds, "run_gpu": True, "save_anim": save_a})
            for dens in ("K3_9", "G2_20"):
                for cid in ("C2", "C3_root", "C5"):
                    seeds = [42, 43] if c in ("N08_walk_turn", "N11_wave_left") and cid in ("C2", "C5") else [42]
                    save_a = (c == "N08_walk_turn" and dens == "G2_20" and cid in ("C2", "C5"))
                    jobs.append({"clip": c, "density": dens, "cond_id": cid, "seeds": seeds, "run_gpu": True, "save_anim": save_a})
    return jobs


def load_clip(clip: str):
    ds_type, emb_src, emb_key, inactive, axial = CLIP_CFG[clip]
    zp = EXP / "inputs" / ds_type / f"{clip}.npz"
    z = np.load(zp, allow_pickle=True)
    gp = z["global_positions"][:60].astype(np.float64)
    lq = z["local_rotations"][:60].astype(np.float64)
    ep = (LLAMA3_EMB / f"captions/{emb_key}.npy") if emb_src == "llama3" else (EXP / f"embeddings/captions/{emb_key}.npy")
    temb = np.load(ep).astype(np.float32)
    return ds_type, gp, lq, temb, inactive, axial


def density_obs(density: str):
    if density == "dense60":
        return list(range(60)), None
    if density == "K3_9":
        return make_keyframe_indices(9, 60), None
    if density == "G2_20":
        obs, lo, hi = make_gap_observed_indices(20, 60)
        return obs, (lo, hi)
    raise ValueError(density)


def eval_deterministic_method(name, root_pos, local_q, ref_pos, ref_q, rig, cond_pack, obs_f, inactive, gap_b, axial):
    p_fk = fk_xbot(root_pos, local_q, rig)
    m = eval_pos_rot_metrics(
        pred_pos_fk=p_fk,
        pred_pos_direct=p_fk,  # deterministic FK/IK has exact Direct==FK!
        pred_local_q=local_q,
        ref_pos=ref_pos,
        ref_local_q=ref_q,
        rig=rig,
        pos_mask=cond_pack["pos_mask"],
        rot_mask=cond_pack["rot_mask"],
        obs_frames=obs_f,
        inactive_joints=inactive,
        gap_bounds=gap_b,
        axial_joints=axial,
    )
    m["method"] = name
    m["elapsed_s"] = 0.0
    m["peak_vram_mb"] = 0.0
    m["is_posthoc"] = False
    m["is_official_native"] = False
    return m, p_fk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["synthetic", "dev", "test", "all"], default="all")
    ap.add_argument("--cond_filter", default="", help="Comma-separated cond_ids to run (e.g. C2,C4,C6)")
    ap.add_argument("--merge_into_existing", action="store_true", help="Replace matching (clip,density,cond_id) rows in existing CSV")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg_text", type=float, default=2.0)
    ap.add_argument("--t_start", type=float, default=0.75)
    ap.add_argument("--limit", type=int, default=0, help="Debug limit on number of jobs")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rig, _, _ = load_xbot52_rig()
    joint_sem = np.load(LLAMA3_EMB / "rigs/xbot52_joint_sem.npy").astype(np.float32)
    names, parents, offsets = rig["joint_names"], rig["parents"], rig["tpos_offsets"]
    model, ca, _ = load_model(str(CKPT), device)

    jobs = build_plan(args.split)
    if args.cond_filter:
        allow = {x.strip() for x in args.cond_filter.split(",") if x.strip()}
        jobs = [j for j in jobs if j["cond_id"] in allow]
    if args.limit > 0:
        jobs = jobs[:args.limit]
    print(f"[Stage 3/4] split={args.split} | total jobs={len(jobs)} | steps={args.steps} cfg={args.cfg_text} t_start={args.t_start}", flush=True)

    out_dir = EXP / "runs/stage3_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    matrix_rows = []
    t_all0 = time.perf_counter()

    for ji, job in enumerate(jobs):
        clip = job["clip"]
        dens = job["density"]
        cid = job["cond_id"]
        seeds = job["seeds"]
        ds_type, gp, lq, temb, inactive, axial = load_clip(clip)
        obs_f, gap_b = density_obs(dens)
        if cid == "C0":
            obs_f = []

        # Build STRICT ZERO-LEAKAGE condition (fixed seed=42 for C6 observation noise/dropout so ALL methods see identical noisy obs!)
        cp = build_decoupled_condition(
            cond_id=cid,
            obs_frames=obs_f,
            gt_global_pos=gp,
            gt_local_quat=lq,
            rig=rig,
            noise_sigma=0.03,
            missing_prob=0.20,
            seed=42,
        )

        # Deterministic baselines (always run on CPU — instant!)
        if cid != "C0":
            for mname, r_arr, q_arr in (
                ("B1_IK", cp["b1_ik_root"], cp["b1_ik_quat"]),
                ("B2_IK_SLERP", cp["b2_slerp_root"], cp["b2_slerp_quat"]),
                ("B3_IK_PCHIP", cp["b3_pchip_root"], cp["b3_pchip_quat"]),
            ):
                # For B1_IK on sparse/gap, only evaluate meaningfully on obs_f (still log full for completeness)
                mm, p_fk = eval_deterministic_method(mname, r_arr, q_arr, gp, lq, rig, cp, obs_f, inactive, gap_b, axial)
                rows.append({
                    "dataset": ds_type, "clip": clip, "density": dens, "cond_id": cid, "seed": 42,
                    "n_pos_locked": int(cp["pos_mask"].sum()), "n_rot_locked": int(cp["rot_mask"].sum()),
                    "root_xz_locked": bool(cp["root_xz_mask"].any()), "root_head_locked": bool(cp["root_head_mask"].any()),
                    **mm,
                })
                if job["save_anim"] and mname == "B3_IK_PCHIP":
                    ad = EXP / "animations" / f"{clip}__{dens}__{cid}"
                    ad.mkdir(parents=True, exist_ok=True)
                    np.savez(ad / "B3_IK_PCHIP.npz", global_positions=p_fk, positions_direct=p_fk, positions_fk=p_fk,
                             local_rotations=q_arr, joint_names=np.array(names), parents=parents, tpos_offsets=offsets, fps=np.array(30))

        # TopX GPU methods: T3_TopX_Pure & T4_TopX_Guided (+ T4_R5 + isolated posthoc_fk_proj!)
        for sd in seeds:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            seg_t3, meta_t3 = sample_conditioned(
                model, ca, rig, temb, joint_sem, 60,
                seed=sd, steps=args.steps, cfg_text=args.cfg_text,
                cond_norm=cp["cond_norm"], cond_mask=cp["cond_mask"],
                init_norm=None, t_start=0.0, device=device,
            )
            dt_t3 = time.perf_counter() - t0
            vram_t3 = torch.cuda.max_memory_allocated() / 1e6
            dec_t3 = decode_motion(seg_t3, rig, origin_xz=cp["origin_xz"], ground_shift_y=cp["ground_shift_y"])
            m_t3 = eval_pos_rot_metrics(
                pred_pos_fk=dec_t3["positions_fk"],
                pred_pos_direct=dec_t3["positions_direct"],
                pred_local_q=dec_t3["local_quat_wxyz"],
                ref_pos=gp, ref_local_q=lq, rig=rig,
                pos_mask=cp["pos_mask"], rot_mask=cp["rot_mask"], obs_frames=obs_f,
                inactive_joints=inactive, gap_bounds=gap_b, axial_joints=axial,
            )
            rows.append({
                "dataset": ds_type, "clip": clip, "density": dens, "cond_id": cid, "seed": sd,
                "method": "C0_Native_Text" if cid == "C0" else "T3_TopX_Pure",
                "elapsed_s": round(dt_t3, 3), "peak_vram_mb": round(vram_t3, 1),
                "is_posthoc": False, "is_official_native": bool(meta_t3["is_official_native"]),
                "n_pos_locked": int(cp["pos_mask"].sum()), "n_rot_locked": int(cp["rot_mask"].sum()),
                "root_xz_locked": bool(cp["root_xz_mask"].any()), "root_head_locked": bool(cp["root_head_mask"].any()),
                **m_t3,
            })
            if job["save_anim"] and sd == 42:
                ad = EXP / "animations" / f"{clip}__{dens}__{cid}"
                export_animation(ad / "T3_TopX_Pure_s42.npz", rig, dec_t3, meta_t3)

            # Isolated post-hoc FK position projection extension on position-constrained modes (C2, C4, C5, C6)
            if cid in ("C2", "C4", "C5", "C6"):
                san_filled = np.nan_to_num(cp["san_pos"], nan=0.0)
                pr_r, pr_q = build_two_bone_ccd_posthoc(
                    dec_t3["positions_fk"][:, 0], dec_t3["local_quat_wxyz"], san_filled, cp["pos_mask"], rig, n_iters=6
                )
                pr_fk = fk_xbot(pr_r, pr_q, rig)
                m_ph = eval_pos_rot_metrics(
                    pred_pos_fk=pr_fk, pred_pos_direct=dec_t3["positions_direct"], pred_local_q=pr_q,
                    ref_pos=gp, ref_local_q=lq, rig=rig,
                    pos_mask=cp["pos_mask"], rot_mask=cp["rot_mask"], obs_frames=obs_f,
                    inactive_joints=inactive, gap_bounds=gap_b, axial_joints=axial,
                )
                rows.append({
                    "dataset": ds_type, "clip": clip, "density": dens, "cond_id": cid, "seed": sd,
                    "method": "T3_posthoc_fk_proj",
                    "elapsed_s": round(dt_t3, 3), "peak_vram_mb": round(vram_t3, 1),
                    "is_posthoc": True, "is_official_native": False,
                    "n_pos_locked": int(cp["pos_mask"].sum()), "n_rot_locked": int(cp["rot_mask"].sum()),
                    "root_xz_locked": bool(cp["root_xz_mask"].any()), "root_head_locked": bool(cp["root_head_mask"].any()),
                    **m_ph,
                })

            # T4 Guided + T4+R5 (skip C0 and C1 since C1 is fully locked)
            if cid not in ("C0", "C1"):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                seg_t4, meta_t4 = sample_conditioned(
                    model, ca, rig, temb, joint_sem, 60,
                    seed=sd, steps=args.steps, cfg_text=args.cfg_text,
                    cond_norm=cp["cond_norm"], cond_mask=cp["cond_mask"],
                    init_norm=cp["init_norm_pchip"], t_start=args.t_start, device=device,
                )
                dt_t4 = time.perf_counter() - t0
                vram_t4 = torch.cuda.max_memory_allocated() / 1e6
                dec_t4 = decode_motion(seg_t4, rig, origin_xz=cp["origin_xz"], ground_shift_y=cp["ground_shift_y"])
                m_t4 = eval_pos_rot_metrics(
                    pred_pos_fk=dec_t4["positions_fk"],
                    pred_pos_direct=dec_t4["positions_direct"],
                    pred_local_q=dec_t4["local_quat_wxyz"],
                    ref_pos=gp, ref_local_q=lq, rig=rig,
                    pos_mask=cp["pos_mask"], rot_mask=cp["rot_mask"], obs_frames=obs_f,
                    inactive_joints=inactive, gap_bounds=gap_b, axial_joints=axial,
                )
                rows.append({
                    "dataset": ds_type, "clip": clip, "density": dens, "cond_id": cid, "seed": sd,
                    "method": "T4_TopX_Guided",
                    "elapsed_s": round(dt_t4, 3), "peak_vram_mb": round(vram_t4, 1),
                    "is_posthoc": False, "is_official_native": False,
                    "n_pos_locked": int(cp["pos_mask"].sum()), "n_rot_locked": int(cp["rot_mask"].sum()),
                    "root_xz_locked": bool(cp["root_xz_mask"].any()), "root_head_locked": bool(cp["root_head_mask"].any()),
                    **m_t4,
                })
                if job["save_anim"] and sd == 42:
                    ad = EXP / "animations" / f"{clip}__{dens}__{cid}"
                    export_animation(ad / "T4_TopX_Guided_s42.npz", rig, dec_t4, meta_t4)

                # T4+R5 (kinematic consistency post-processing using observed frames ONLY!)
                r5_p, r5_q = kinematic_correct_r5(
                    dec_t4["local_quat_wxyz"],
                    dec_t4["positions_fk"][:, 0],
                    cp["b3_pchip_quat"],
                    cp["b3_pchip_root"],
                    obs_f,
                    offsets,
                    parents,
                    blend_k=3,
                    smooth_win=5,
                )
                m_r5 = eval_pos_rot_metrics(
                    pred_pos_fk=r5_p, pred_pos_direct=dec_t4["positions_direct"], pred_local_q=r5_q,
                    ref_pos=gp, ref_local_q=lq, rig=rig,
                    pos_mask=cp["pos_mask"], rot_mask=cp["rot_mask"], obs_frames=obs_f,
                    inactive_joints=inactive, gap_bounds=gap_b, axial_joints=axial,
                )
                rows.append({
                    "dataset": ds_type, "clip": clip, "density": dens, "cond_id": cid, "seed": sd,
                    "method": "T4_R5",
                    "elapsed_s": round(dt_t4, 3), "peak_vram_mb": round(vram_t4, 1),
                    "is_posthoc": True, "is_official_native": False,
                    "n_pos_locked": int(cp["pos_mask"].sum()), "n_rot_locked": int(cp["rot_mask"].sum()),
                    "root_xz_locked": bool(cp["root_xz_mask"].any()), "root_head_locked": bool(cp["root_head_mask"].any()),
                    **m_r5,
                })
                if job["save_anim"] and sd == 42:
                    ad = EXP / "animations" / f"{clip}__{dens}__{cid}"
                    ad.mkdir(parents=True, exist_ok=True)
                    np.savez(ad / "T4_R5_s42.npz", global_positions=r5_p, positions_direct=dec_t4["positions_direct"], positions_fk=r5_p,
                             local_rotations=r5_q, joint_names=np.array(names), parents=parents, tpos_offsets=offsets, fps=np.array(30))

        matrix_rows.append({
            "clip": clip, "dataset": ds_type, "density": dens, "cond_id": cid,
            "seeds": ",".join(map(str, seeds)), "status": "DONE",
        })
        if (ji + 1) % 5 == 0 or ji == 0 or ji == len(jobs) - 1:
            dt_now = time.perf_counter() - t_all0
            last = [r for r in rows if r["clip"] == clip and r["density"] == dens and r["cond_id"] == cid and r["method"].startswith("T3_TopX")]
            msg = f"T3 fk={last[0]['fk_pos_rms']:.4f} dir={last[0]['direct_pos_rms']:.4f} rot={last[0]['rot_err_deg']:.1f}°" if last else ""
            print(f"  [{ji+1}/{len(jobs)}] {clip} | {dens} | {cid} | {msg} | elapsed={dt_now:.1f}s", flush=True)

    # Save CSV + JSON (merging into existing if requested so untouched C0/C1/C3/C5 stay valid!)
    suffix = f"_{args.split}{args.tag}"
    mdir = EXP / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    csv_p = mdir / f"stage3_4_results{suffix}.csv"
    if args.merge_into_existing and csv_p.exists():
        replaced = {(j["clip"], j["density"], j["cond_id"]) for j in jobs}
        with open(csv_p, encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        kept = [r for r in old_rows if (r["clip"], r["density"], r["cond_id"]) not in replaced]
        all_out = kept + rows
    else:
        all_out = rows
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_out)
    json_p = mdir / f"stage3_4_results{suffix}.json"
    json_p.write_text(json.dumps({"args": vars(args), "total_elapsed_s": round(time.perf_counter() - t_all0, 2), "rows": all_out}, indent=2), encoding="utf-8")

    # Append/save experiment matrix
    mat_p = out_dir / f"matrix{suffix}.csv"
    if args.merge_into_existing and mat_p.exists():
        replaced = {(j["clip"], j["density"], j["cond_id"]) for j in jobs}
        with open(mat_p, encoding="utf-8") as f:
            old_m = list(csv.DictReader(f))
        kept_m = [r for r in old_m if (r["clip"], r["density"], r["cond_id"]) not in replaced]
        all_m = kept_m + matrix_rows
    else:
        all_m = matrix_rows
    with open(mat_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        w.writeheader()
        w.writerows(all_m)
    print(f"[Stage 3/4] DONE in {time.perf_counter()-t_all0:.1f}s | new_rows={len(rows)} total_rows={len(all_out)} -> {csv_p}", flush=True)


if __name__ == "__main__":
    main()
