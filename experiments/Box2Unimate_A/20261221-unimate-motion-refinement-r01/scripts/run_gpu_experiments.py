#!/usr/bin/env python3
"""Unified GPU runner for 20261221-unimate-motion-refinement-r01.
Loads checkpoint, model, and T5 encoder ONCE, with HF offline cache enabled.

Supports phases:
  - exp1      : Keyframe density (K1=30, K2=15, K3=9, K4=4, K5=2) -> B3 official vs B4 repaired
  - exp2_body : Continuous full-body gaps (G1=10, G2=20, G3=30, G4=45)
  - exp2_limb : Single-limb gaps (left_arm, right_leg) x (G1..G4)
  - exp3_dev  : Flow Matching partial-noise refinement prototype & t_start ablation
                (t_start in {0.75 (low), 0.50 (med), 0.25 (high), 0.00 (pure noise R2)})
  - exp3_test : Held-out D3-test evaluation with FROZEN t_start & 4 seeds (42, 43, 44, 45)

ALWAYS saves raw model outputs (`raw_outputs.npz`) and R5 kinematic-corrected outputs
(`r5_outputs.npz`) separately — NEVER mutates raw outputs!
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
PREV = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01")
UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
EXP_CKPT_DIR = UNI / "outputs/unimate_uniml3d_f60_v3"
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")
RIG_NAME = "XBot52"
CKPT_SHA = "f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6"

sys.path.insert(0, str(EXP / "scripts"))
from common_refinement import (
    LEFT_ARM_CHAIN,
    RIGHT_LEG_CHAIN,
    build_hml_full_pose_mask,
    build_hml_limb_gap_mask,
    encode_poses_to_unimate,
    eval_refinement_metrics,
    interp_pose_sequence,
    kinematic_correct_r5,
    make_gap_observed_indices,
    make_keyframe_indices,
    reflow_sample_ode,
)


def load_all_clips():
    clips = {}
    syn_m = json.loads((PREV / "inputs/synthetic/manifest.json").read_text(encoding="utf-8"))
    for sid, info in syn_m.items():
        z = np.load(PREV / "features/encoded" / f"{sid}.npz")
        clips[sid] = {
            "id": sid, "dataset": "D1_synthetic", "split": "eval",
            "prompt": info["prompt"],
            "gpos": z["gt_global_positions"][:60].astype(np.float64),
            "lrot": z["gt_local_rotations"][:60].astype(np.float64),
            "names": [str(x) for x in z["joint_names"].tolist()],
            "parents": z["parents"].astype(np.int32),
            "offsets": z["tpos_offsets"].astype(np.float64),
        }
    real_m = json.loads((PREV / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))
    for vn, info in real_m.items():
        m5 = np.load(info["M5_win60_motion_npz"])
        clips[vn] = {
            "id": vn, "dataset": "D2_real_m5ref", "split": "eval",
            "prompt": info["prompt"],
            "gpos": m5["global_positions"][:60].astype(np.float64),
            "lrot": m5["local_rotations"][:60].astype(np.float64),
            "names": [str(x) for x in m5["joint_names"].tolist()],
            "parents": m5["parents"].astype(np.int32),
            "offsets": m5["tpos_offsets"].astype(np.float64),
        }
    d3_m = json.loads((EXP / "inputs/natural_motion/manifest.json").read_text(encoding="utf-8"))
    for cid, info in d3_m.items():
        z = np.load(EXP / "inputs/natural_motion" / f"{cid}.npz")
        clips[cid] = {
            "id": cid, "dataset": f"D3_natural_{info['split']}", "split": info["split"],
            "prompt": info["prompt"],
            "gpos": z["global_positions"][:60].astype(np.float64),
            "lrot": z["local_rotations"][:60].astype(np.float64),
            "names": [str(x) for x in z["joint_names"].tolist()],
            "parents": z["parents"].astype(np.int32),
            "offsets": z["tpos_offsets"].astype(np.float64),
        }
    return clips


def pad_61(arr):
    return np.concatenate([arr, arr[-1:]], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["exp1", "exp2_body", "exp2_limb", "exp3_dev", "exp3_test"], required=True)
    ap.add_argument("--frozen_t_start", type=float, default=0.75)
    ap.add_argument("--frozen_init", choices=["slerp", "pchip"], default="pchip")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43])
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    os.chdir(UNI)
    sys.path.insert(0, str(UNI))
    import torch
    from accelerate.utils import set_seed
    from Animation import Animation, positions_global
    from Quaternions import Quaternions
    from data_process.utils.skeleton import get_root_facing_quat
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.dataset.transforms import apply_normalization
    from unimate.inference.generate import ClassifierFreeSampleModel
    from unimate.inference.sample import (
        _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder, _release_gpu
    )
    from unimate.models.factory import create_model
    from unimate.utils.motion_utils import (
        compute_rots_from_tpos, compute_unimate_motion_feats,
        recover_unimate_anim_from_rot, recover_unimate_joint_pos_from_rot,
    )

    ck = EXP_CKPT_DIR / "checkpoints/checkpoint_step_150000.pt"
    h = hashlib.sha256()
    with ck.open("rb") as f:
        for blk in iter(lambda: f.read(2 ** 24), b""):
            h.update(blk)
    assert h.hexdigest() == CKPT_SHA

    c = MainConfig.from_json(EXP_CKPT_DIR / "config.json")
    rig = np.load(RIG_COND, allow_pickle=True).item()[RIG_NAME]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    face = [names.index("mixamorig:RightUpLeg"), names.index("mixamorig:LeftUpLeg")]
    stats = np.load(EXP_CKPT_DIR / "dataset_stats.npy", allow_pickle=True).item()["mixamo"]
    mean = np.tile(stats["mean_local"], (52, 1)).astype(np.float64)
    mean[0] = stats["mean_root"]
    std = np.tile(stats["std_local"], (52, 1)).astype(np.float64)
    std[0] = stats["std_root"]

    all_clips = load_all_clips()

    # Select exact clip sets per phase
    if args.phase == "exp1":
        # Representative 8 clips spanning D1, D2, D3-dev across all 5 densities (K1..K5)
        clip_ids = [
            "S02_standing_idle", "S03_left_arm_raise", "S06_right_leg_knee",
            "standing-lifting_arm", "tpose-arms",
            "N01_walk", "N03_jump", "N06_arm_swing_step",
        ]
    elif args.phase == "exp2_body":
        clip_ids = [
            "S03_left_arm_raise", "S06_right_leg_knee",
            "standing-lifting_arm", "tpose-arms",
            "N01_walk", "N03_jump", "N05_turn", "N06_arm_swing_step",
        ]
    elif args.phase == "exp2_limb":
        clip_ids = [
            "S03_left_arm_raise", "S06_right_leg_knee",
            "standing-lifting_arm", "standing-leg-knee",
            "N01_walk", "N03_jump", "N04_wave", "N06_arm_swing_step",
        ]
    elif args.phase == "exp3_dev":
        # Stage B prototype & t_start ablation on dev set!
        clip_ids = [
            "S02_standing_idle", "S03_left_arm_raise",
            "N01_walk", "N03_jump", "N05_turn", "N06_arm_swing_step",
        ]
    elif args.phase == "exp3_test":
        # Stage C held-out test set (all 6 unseen D3-test clips!)
        clip_ids = [
            "N07_run", "N08_walk_turn", "N09_squat_hold",
            "N10_jump_forward", "N11_wave_left", "N12_punch_kick",
        ]

    # Build jobs list
    jobs = []
    larm = [names.index(f"mixamorig:{n}") for n in LEFT_ARM_CHAIN]
    rleg = [names.index(f"mixamorig:{n}") for n in RIGHT_LEG_CHAIN]

    for cid in clip_ids:
        if args.phase == "exp1":
            for ktag, kc in [("K1_30", 30), ("K2_15", 15), ("K3_9", 9), ("K4_4", 4), ("K5_2", 2)]:
                obs = make_keyframe_indices(kc, 60)
                # B4 repaired (A5 full pose on obs) on all 8 clips
                jobs.append((cid, ktag, "B4_repaired_sparse", obs, None, None, "slerp", 0.0, False))
                # B3 official (B,1,1,T) on 4 anchor clips to verify exact parity
                if cid in ("S03_left_arm_raise", "standing-lifting_arm", "N01_walk", "N03_jump"):
                    jobs.append((cid, ktag, "B3_official_inbetween", obs, None, None, "slerp", 0.0, True))
        elif args.phase == "exp2_body":
            for gtag, gl in [("G1_10", 10), ("G2_20", 20), ("G3_30", 30), ("G4_45", 45)]:
                obs, glo, ghi = make_gap_observed_indices(gl, 60)
                jobs.append((cid, gtag, "UniMate_body_gap", obs, (glo, ghi), None, "slerp", 0.0, False))
        elif args.phase == "exp2_limb":
            for gtag, gl in [("G1_10", 10), ("G2_20", 20), ("G3_30", 30), ("G4_45", 45)]:
                obs, glo, ghi = make_gap_observed_indices(gl, 60)
                for scope, tjs in (("left_arm", larm), ("right_leg", rleg)):
                    jobs.append((cid, f"{gtag}|{scope}", f"UniMate_{scope}_gap", obs, (glo, ghi), tjs, "slerp", 0.0, False))
        elif args.phase == "exp3_dev":
            # Evaluate BOTH K3_9 (sparse) and G3_30 (1.0s continuous gap) across all 3 strengths + pure noise R2!
            tasks = [
                ("K3_9", make_keyframe_indices(9, 60), None),
                ("G3_30", make_gap_observed_indices(30, 60)[0], make_gap_observed_indices(30, 60)[1:]),
            ]
            for tname, obs, gbounds in tasks:
                jobs.append((cid, tname, "R2_pure_noise", obs, gbounds, None, "slerp", 0.0, False))
                for t_st, slbl in [(0.75, "low075"), (0.50, "med050"), (0.25, "high025")]:
                    jobs.append((cid, tname, f"R3_slerp_{slbl}", obs, gbounds, None, "slerp", t_st, False))
                    jobs.append((cid, tname, f"R4_pchip_{slbl}", obs, gbounds, None, "pchip", t_st, False))
        elif args.phase == "exp3_test":
            # Held-out evaluation: ZERO tuning! Use frozen t_start across K3_9, G2_20, G3_30, G4_45!
            ts_tag = f"t{int(round(args.frozen_t_start*100)):03d}"
            tasks = [
                ("K3_9", make_keyframe_indices(9, 60), None),
                ("G2_20", make_gap_observed_indices(20, 60)[0], make_gap_observed_indices(20, 60)[1:]),
                ("G3_30", make_gap_observed_indices(30, 60)[0], make_gap_observed_indices(30, 60)[1:]),
                ("G4_45", make_gap_observed_indices(45, 60)[0], make_gap_observed_indices(45, 60)[1:]),
            ]
            for tname, obs, gbounds in tasks:
                jobs.append((cid, tname, "R2_pure_noise", obs, gbounds, None, "slerp", 0.0, False))
                jobs.append((cid, tname, f"R3_slerp_{ts_tag}", obs, gbounds, None, "slerp", args.frozen_t_start, False))
                jobs.append((cid, tname, f"R4_pchip_{ts_tag}", obs, gbounds, None, "pchip", args.frozen_t_start, False))

    total_calls = len(jobs) * len(args.seeds)
    print(f"[{args.phase}] {len(clip_ids)} clips, {len(jobs)} job configs x {len(args.seeds)} seeds = {total_calls} samples", flush=True)

    dev = torch.device("cuda:0")
    ds = create_skeleton_dataset(c.dataset, c.model, str(EXP_CKPT_DIR / "dataset_stats.npy"))
    assert ds.motion_dataset.add_cond_object(RIG_NAME, rig, "mixamo") == "mixamo"

    enc = _make_text_encoder(c, dev)
    caps = {cid: _encode_prompt(enc, all_clips[cid]["prompt"]) for cid in clip_ids}
    del enc
    _release_gpu()

    refs, conds = {}, {}
    for cid in clip_ids:
        ref, cond = create_sample_condition(c, ds, test_case_captions=[(RIG_NAME, all_clips[cid]["prompt"], caps[cid])])
        refs[cid] = tuple(ref.shape)
        conds[cid] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in cond.items()}

    dif, sampler = _build_diffusion(c)
    model = create_model(c.dataset, c.model)
    _load_checkpoint(model, str(ck), c)
    model.to(dev).eval()
    sample_model = ClassifierFreeSampleModel(model, cfg_scale=3)
    print(f"[{args.phase}] Loaded model onto {torch.cuda.get_device_name(0)}", flush=True)

    # Pre-encode clean reference features per clip (ONLY used for kept mask slots!)
    enc_cache = {}
    for cid in clip_ids:
        cl = all_clips[cid]
        _, norm_gt, _ = encode_poses_to_unimate(
            pad_61(cl["lrot"]), pad_61(cl["gpos"][:, 0]), parents, offsets, mean, std,
            Animation, Quaternions, positions_global, get_root_facing_quat,
            compute_rots_from_tpos, compute_unimate_motion_feats, apply_normalization, face,
        )
        enc_cache[cid] = norm_gt  # (60, 52, 12)

    out_path = EXP / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    run_subdir = {
        "exp1": "keyframe_density",
        "exp2_body": "missing_motion",
        "exp2_limb": "missing_motion",
        "exp3_dev": "refinement/dev",
        "exp3_test": "refinement/test",
    }[args.phase]

    done = 0
    t_all = time.monotonic()
    for cid, task_tag, mtag, obs, gbounds, tjs, init_meth, t_start, is_official_bt in jobs:
        cl = all_clips[cid]
        sh = refs[cid]
        _, J_pad, D, T_pad = sh
        norm_gt = enc_cache[cid]

        # Build ZERO-LEAKAGE interpolation init (strictly reads only `obs` frames / non-missing joints!)
        init_p, init_q = interp_pose_sequence(
            cl["lrot"], cl["gpos"][:, 0], obs, init_meth, offsets, parents, target_joints=tjs
        )
        _, norm_init, _ = encode_poses_to_unimate(
            pad_61(init_q), pad_61(init_p[:, 0]), parents, offsets, mean, std,
            Animation, Quaternions, positions_global, get_root_facing_quat,
            compute_rots_from_tpos, compute_unimate_motion_feats, apply_normalization, face,
        )

        # Build exact mask (NO leakage!)
        if is_official_bt:
            mask_np = np.zeros((1, 1, 1, T_pad), dtype=bool)
            mask_np[0, 0, 0, obs] = True
            # Still zero out hidden frames in x1_known!
            x1_np = np.zeros(sh, dtype=np.float32)
            x1_np[0, :52, :, :60] = norm_init.transpose(1, 2, 0)
            for t_o in obs:
                x1_np[0, :52, :, t_o] = norm_gt[t_o]
        elif tjs is not None and gbounds is not None:
            mask_np = build_hml_limb_gap_mask((J_pad, D, T_pad), gbounds[0], gbounds[1], tjs, parents, n_valid=60)[None]
            x1_np = np.zeros(sh, dtype=np.float32)
            # Only fill observed positions from gt; missing slots hold init (ignored by mask anyway)
            x1_np[0, :52, :, :60] = np.where(mask_np[0, :52, :, :60], norm_gt.transpose(1, 2, 0), norm_init.transpose(1, 2, 0))
        else:
            mask_np = build_hml_full_pose_mask((J_pad, D, T_pad), obs, n_valid=60)[None]
            x1_np = np.zeros(sh, dtype=np.float32)
            x1_np[0, :52, :, :60] = np.where(mask_np[0, :52, :, :60], norm_gt.transpose(1, 2, 0), norm_init.transpose(1, 2, 0))

        x_init_np = np.zeros(sh, dtype=np.float32)
        x_init_np[0, :52, :, :60] = norm_init.transpose(1, 2, 0)

        x1_t = torch.from_numpy(x1_np).to(dev)
        xi_t = torch.from_numpy(x_init_np).to(dev)
        m_t = torch.from_numpy(mask_np).to(dev)

        for seed in args.seeds:
            done += 1
            rkey = f"{cid}|{task_tag}|{mtag}|s{seed}"
            if rkey in results:
                print(f"[{done:03d}/{total_calls}] SKIP {rkey}", flush=True)
                continue

            set_seed(seed)
            eps = torch.randn(sh, device=dev)
            t0 = time.monotonic()
            with torch.inference_mode():
                g = reflow_sample_ode(
                    sample_model, sampler.transport, conds[cid], x1_t, m_t, xi_t, eps,
                    t_start=t_start, base_steps=50, device=dev,
                ).cpu().numpy()
            elapsed = time.monotonic() - t0
            assert np.isfinite(g).all()
            kept_err = float(np.max(np.abs((g - x1_np)[np.broadcast_to(mask_np, sh)])))
            assert kept_err < 1e-4, f"kept_err={kept_err}"

            feat_out = g[0, :52, :, :60].transpose(2, 0, 1).astype(np.float64) * std + mean
            anim_out = recover_unimate_anim_from_rot(feat_out, parents, offsets)
            raw_pos = positions_global(anim_out)
            raw_lrot = anim_out.rotations.qs

            m_raw = eval_refinement_metrics(
                raw_pos, raw_lrot, cl["gpos"], cl["lrot"], parents, names, obs,
                gap_bounds=gbounds, active_joints=tjs,
            )
            m_raw["elapsed_s"] = round(elapsed, 2)
            m_raw["kept_norm_max_err"] = round(kept_err, 8)
            m_raw["dataset"] = cl["dataset"]
            m_raw["t_start"] = t_start
            m_raw["init_method"] = init_meth if t_start > 0 else "none"

            # Save raw output & compute R5 kinematic correction separately (for exp3!)
            save_dir = EXP / "runs" / run_subdir / cid / f"{task_tag.replace('|','_')}_{mtag}_s{seed}"
            save_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                save_dir / "raw_outputs.npz",
                global_positions=raw_pos.astype(np.float32),
                local_rotations=raw_lrot.astype(np.float32),
                features_denorm=feat_out.astype(np.float32),
                joint_names=np.asarray(names),
                parents=parents,
                tpos_offsets=offsets,
                obs_frames=np.asarray(obs, dtype=np.int32),
                fps=30,
            )
            results[rkey] = m_raw

            # For exp3_dev & exp3_test, also compute & save R5 kinematic-corrected version separately!
            r5_msg = ""
            if args.phase in ("exp3_dev", "exp3_test"):
                r5_pos, r5_lrot = kinematic_correct_r5(
                    raw_lrot, raw_pos[:, 0], init_q, init_p[:, 0], obs, offsets, parents,
                    blend_k=3, smooth_win=5, missing_joints=tjs,
                )
                m_r5 = eval_refinement_metrics(
                    r5_pos, r5_lrot, cl["gpos"], cl["lrot"], parents, names, obs,
                    gap_bounds=gbounds, active_joints=tjs,
                )
                m_r5["dataset"] = cl["dataset"]
                m_r5["t_start"] = t_start
                m_r5["init_method"] = init_meth if t_start > 0 else "none"
                m_r5["parent_raw_key"] = rkey
                np.savez_compressed(
                    save_dir / "r5_outputs.npz",
                    global_positions=r5_pos.astype(np.float32),
                    local_rotations=r5_lrot.astype(np.float32),
                    joint_names=np.asarray(names),
                    parents=parents,
                    tpos_offsets=offsets,
                    obs_frames=np.asarray(obs, dtype=np.int32),
                    fps=30,
                )
                results[f"{cid}|{task_tag}|{mtag}_R5|s{seed}"] = m_r5
                r5_msg = f" | R5:nkf={m_r5['nkf_fk_all_rel_bu']:.4f}/bdry={m_r5['boundary_jump_bu']:.4f}/j={m_r5['jerk_p95']:.0f}"

            print(
                f"[{done:03d}/{total_calls}] {cid:20s} {task_tag:14s} {mtag:22s} s{seed} ({elapsed:.1f}s) | "
                f"nkf={m_raw['nkf_fk_all_rel_bu']:.4f} rot={m_raw['nkf_rot_mean_deg']:.1f}d "
                f"bdry={m_raw['boundary_jump_bu']:.4f} j={m_raw['jerk_p95']:.0f}{r5_msg}",
                flush=True,
            )

        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== PHASE {args.phase} COMPLETE in {time.monotonic()-t_all:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
