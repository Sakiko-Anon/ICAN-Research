#!/usr/bin/env python3
"""Stage 5: DancingBox real Simple_Test 6-clip control chain evaluation.

Evaluates ALL 5 required real MoCap routes strictly on the audited win60 @ 30 FPS timeline:
  1. DB_dir_only:        BBox unit limb directions ONLY -> minimal-arc Swing IK -> TopX T3 & T4
                         (also reports raw deterministic Swing IK baseline `B1_dir_ik`)
  2. DB_pos_naive_bbox:  Raw BBox centers treated directly as joint positions (naive failure demo!)
                         vs `DB_pos_derived`: X-Bot retargeted joint endpoints derived from BBox axes
  3. DB_pos_dir:         Derived joint positions + BBox unit limb directions combined -> TopX T3 & T4
  4. DB_ik_full:         Traditional split-limb IK full pose (`M5` proxy reference; explicitly NOT GT!)
  5. DB_ik_topx_guided:  Zero-leakage IK init (from BBox axes only!) + TopX T4 guided refinement (+ T4+R5)

Strictly distinguishes:
  - Raw BBox segment midpoint (`centers_60_pi3` / `naive_centers_bu`) vs joint center (`derived_pos`)
  - Exact observed MoCap frames (`is_exact_sample`) vs resampled/interpolated frames
  - `M5 Direct IK` as proxy reference (NOT real 3D ground truth!)
"""
from __future__ import annotations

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
from common_refinement import kinematic_correct_r5  # noqa: E402
from pos_rot_control_lib import (  # noqa: E402
    eval_pos_rot_metrics,
    solve_dir_only_ik,
    solve_pos_only_ik,
    unit,
)
from scripts.generate import load_model  # noqa: E402

CLIPS_CFG = {
    "standing-idle": ("xbot_idle_obj", XBOT_LEFT_ARM + XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(15, 18), (18, 20)]),
    "standing-lifting_arm": ("xbot_left_arm_raise_obj", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(15, 18), (18, 20)]),
    "standing-bending_elbow": ("xbot_left_elbow_bend_obj", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(15, 18), (18, 20)]),
    "standing-arm-elbow": ("xbot_left_arm_compound_obj", XBOT_RIGHT_ARM + XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(15, 18), (18, 20)]),
    "standing-leg-knee": ("xbot_right_leg_knee_obj", XBOT_LEFT_ARM + XBOT_RIGHT_ARM + XBOT_LEFT_LEG, [(2, 5), (5, 8)]),
    "tpose-arms": ("xbot_dual_arms_opp_obj", XBOT_LEFT_LEG + XBOT_RIGHT_LEG, [(15, 18), (18, 20), (16, 19), (19, 21)]),
}
LIMB_MAP = {
    "left_upper_arm": (15, 18),
    "left_forearm": (18, 20),
    "right_upper_arm": (16, 19),
    "right_forearm": (19, 21),
    "right_thigh": (2, 5),
    "right_shin": (5, 8),
    "left_thigh": (3, 6),
    "left_shin": (6, 9),
}


def mean_bone_dir_err_deg(pred_pos: np.ndarray, axes_60: np.ndarray, labels: list[str], valid_60: np.ndarray) -> float:
    """Direct angular consistency error (degrees) against raw DancingBox BBox PCA limb axes!"""
    errs = []
    for k, lname in enumerate(labels):
        if lname not in LIMB_MAP:
            continue
        p_j, c_j = LIMB_MAP[lname]
        for t in range(len(pred_pos)):
            if not valid_60[t, k]:
                continue
            v_pred = unit(pred_pos[t, c_j] - pred_pos[t, p_j])
            v_obs = unit(axes_60[t, k])
            dot = float(np.clip(np.dot(v_pred, v_obs), -1.0, 1.0))
            errs.append(float(np.degrees(np.arccos(dot))))
    return float(np.mean(errs)) if errs else float("nan")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rig, _, _ = load_xbot52_rig()
    joint_sem = np.load(LLAMA3_EMB / "rigs/xbot52_joint_sem.npy").astype(np.float32)
    names, parents, offsets = rig["joint_names"], rig["parents"], rig["tpos_offsets"]
    model, ca, _ = load_model(str(CKPT), device)

    rows = []
    out_dir = EXP / "runs/stage5_dancingbox"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all0 = time.perf_counter()

    for clip, (pkey, inactive, target_bones) in CLIPS_CFG.items():
        z = np.load(EXP / f"inputs/dancingbox/{clip}.npz", allow_pickle=True)
        labels = [str(x) for x in z["labels"]]
        axes_60 = z["axes_60"].astype(np.float64)
        naive_centers_bu = z["naive_centers_bu"].astype(np.float64)
        valid_60 = z["valid_60"].astype(bool)
        is_exact = z["is_exact_sample"].astype(bool)
        base_q = z["base_local_q"].astype(np.float64)
        derived_pos = z["derived_pos"].astype(np.float64)
        derived_pos_mask = z["derived_pos_mask"].astype(bool)
        m5_pos = z["m5_proxy_pos"].astype(np.float64)
        m5_quat = z["m5_proxy_quat"].astype(np.float64)
        temb = np.load(LLAMA3_EMB / f"captions/{pkey}.npy").astype(np.float32)
        T, J = 60, 52

        # Build zero-leakage Swing IK strictly from raw BBox limb axes & base pose
        limb_dirs, dir_valid = {}, {}
        rot_mask_dir = np.zeros((T, J), dtype=bool)
        for k, lname in enumerate(labels):
            if lname in LIMB_MAP:
                pc = LIMB_MAP[lname]
                limb_dirs[pc] = axes_60[:, k]
                dir_valid[pc] = valid_60[:, k]
                rot_mask_dir[:, pc[0]] = valid_60[:, k]
        ik_root, ik_quat = solve_dir_only_ik(limb_dirs, dir_valid, rig, base_local_q=base_q, root_pos=np.tile(offsets[0][None], (T, 1)))
        ik_pos = fk_xbot(ik_root, ik_quat, rig)

        # Build naive BBox-center pos array mapped to proximal joints (demonstrating why BBox center != joint center!)
        naive_pos = derived_pos.copy()
        naive_mask = np.zeros((T, J), dtype=bool)
        naive_mask[:, 0] = True
        for k, lname in enumerate(labels):
            if lname in LIMB_MAP:
                p_j, c_j = LIMB_MAP[lname]
                naive_pos[:, p_j] = naive_centers_bu[:, k]
                naive_mask[:, p_j] = valid_60[:, k]

        # Build zero-leakage encoded condition base strictly from IK (NO M5 proxy read!)
        enc_ik = encode_motion(ik_root, ik_quat, rig)
        mu, sd = enc_ik["mu"], enc_ik["sd"]
        ox, oz = float(enc_ik["origin_xz"][0]), float(enc_ik["origin_xz"][1])
        gy = float(enc_ik["ground_shift_y"])
        smooth_xz = enc_ik["raw"][:, 0, 13:15] + np.array([ox, oz])[None]

        # Route 4: Traditional IK full pose (baseline proxy; exact match to BBox axes!)
        m_ik = eval_pos_rot_metrics(
            pred_pos_fk=ik_pos, pred_pos_direct=ik_pos, pred_local_q=ik_quat,
            ref_pos=m5_pos, ref_local_q=m5_quat, rig=rig,
            pos_mask=derived_pos_mask, rot_mask=rot_mask_dir, obs_frames=list(range(T)),
            inactive_joints=inactive,
        )
        rows.append({
            "clip": clip, "route": "R4_DB_ik_full", "seed": 42, "elapsed_s": 0.0, "peak_vram_mb": 0.0,
            "bbox_dir_err_deg": round(mean_bone_dir_err_deg(ik_pos, axes_60, labels, valid_60), 4),
            "exact_mocap_frames": int(is_exact.sum()),
            "valid_frac": float(valid_60.mean()),
            **m_ik,
        })

        # Helper to overwrite pos channels in normalized condition with given pos_arr
        def _make_cond_norm(pos_arr, pos_m):
            cn = enc_ik["norm"].copy()
            for t in range(T):
                for j in range(J):
                    if pos_m[t, j]:
                        qp = np.array([pos_arr[t, j, 0] - smooth_xz[t, 0], pos_arr[t, j, 1] + gy, pos_arr[t, j, 2] - smooth_xz[t, 1]])
                        cn[t, j, 0:3] = ((qp.astype(np.float32) - mu[j, 0:3]) / (sd[j, 0:3] + 1e-6))
            return cn

        # Build the 4 TopX real-input routes
        route_defs = []
        # Route 1: BBox limb direction ONLY (no derived positions locked, except root anchored)
        cm1 = np.zeros((T, J, 17), dtype=bool)
        cm1[:, :, 3:9] = rot_mask_dir[:, :, None]
        cm1[:, 0, 0:3] = True
        cm1[:, 0, 13:15] = True
        route_defs.append(("R1_DB_dir_only", enc_ik["norm"].copy(), cm1, np.zeros((T, J), dtype=bool), rot_mask_dir, None, 0.0, [42, 43]))

        # Route 2a: Raw naive BBox centers treated as joint positions (no rot lock)
        cm2n = np.zeros((T, J, 17), dtype=bool)
        cm2n[:, :, 0:3] = naive_mask[:, :, None]
        cm2n[:, 0, 13:15] = True
        route_defs.append(("R2a_DB_pos_naive_bbox", _make_cond_norm(naive_pos, naive_mask), cm2n, naive_mask, np.zeros((T, J), dtype=bool), None, 0.0, [42]))

        # Route 2b: Derived X-Bot joint positions from BBox axes (no rot lock)
        cm2d = np.zeros((T, J, 17), dtype=bool)
        cm2d[:, :, 0:3] = derived_pos_mask[:, :, None]
        cm2d[:, 0, 13:15] = True
        route_defs.append(("R2b_DB_pos_derived", _make_cond_norm(derived_pos, derived_pos_mask), cm2d, derived_pos_mask, np.zeros((T, J), dtype=bool), None, 0.0, [42, 43]))

        # Route 3: Derived joint positions + BBox limb directions combined
        cm3 = cm1 | cm2d
        route_defs.append(("R3_DB_pos_dir", _make_cond_norm(derived_pos, derived_pos_mask), cm3, derived_pos_mask, rot_mask_dir, None, 0.0, [42, 43]))

        # Route 5: Zero-leakage IK init + TopX T4 guided refinement (with pos+dir lock)
        route_defs.append(("R5_DB_ik_topx_guided", _make_cond_norm(derived_pos, derived_pos_mask), cm3, derived_pos_mask, rot_mask_dir, enc_ik["norm"], 0.75, [42, 43]))

        # Save R4 IK anim for representative clips
        ad_root = EXP / "animations" / f"DB__{clip}"
        ad_root.mkdir(parents=True, exist_ok=True)
        np.savez(ad_root / "R4_DB_ik_full.npz", global_positions=ik_pos, positions_direct=ik_pos, positions_fk=ik_pos,
                 local_rotations=ik_quat, joint_names=np.array(names), parents=parents, tpos_offsets=offsets, fps=np.array(30))

        for rname, cnorm, cmask, pm_eval, rm_eval, init_n, t_s, seeds in route_defs:
            for sd in seeds:
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                seg, meta = sample_conditioned(
                    model, ca, rig, temb, joint_sem, T,
                    seed=sd, steps=50, cfg_text=2.0,
                    cond_norm=cnorm, cond_mask=cmask,
                    init_norm=init_n, t_start=t_s, device=device,
                )
                dt = time.perf_counter() - t0
                vram = torch.cuda.max_memory_allocated() / 1e6
                dec = decode_motion(seg, rig, origin_xz=enc_ik["origin_xz"], ground_shift_y=gy)
                mm = eval_pos_rot_metrics(
                    pred_pos_fk=dec["positions_fk"], pred_pos_direct=dec["positions_direct"], pred_local_q=dec["local_quat_wxyz"],
                    ref_pos=m5_pos, ref_local_q=m5_quat, rig=rig,
                    pos_mask=pm_eval, rot_mask=rm_eval, obs_frames=list(range(T)),
                    inactive_joints=inactive,
                )
                rows.append({
                    "clip": clip, "route": rname, "seed": sd, "elapsed_s": round(dt, 3), "peak_vram_mb": round(vram, 1),
                    "bbox_dir_err_deg": round(mean_bone_dir_err_deg(dec["positions_fk"], axes_60, labels, valid_60), 4),
                    "exact_mocap_frames": int(is_exact.sum()),
                    "valid_frac": float(valid_60.mean()),
                    **mm,
                })
                if sd == 42 and clip in ("standing-lifting_arm", "standing-arm-elbow", "standing-leg-knee", "tpose-arms"):
                    export_animation(ad_root / f"{rname}_s42.npz", rig, dec, meta)

        print(f"  [DB] {clip} done (elapsed={time.perf_counter()-t_all0:.1f}s)", flush=True)

    mdir = EXP / "metrics"
    csv_p = mdir / "stage5_dancingbox_results.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (mdir / "stage5_dancingbox_results.json").write_text(json.dumps({"rows": rows, "total_elapsed_s": round(time.perf_counter()-t_all0, 2)}, indent=2), encoding="utf-8")
    print(f"[Stage 5] DONE in {time.perf_counter()-t_all0:.1f}s | rows={len(rows)} -> {csv_p}", flush=True)


if __name__ == "__main__":
    main()
