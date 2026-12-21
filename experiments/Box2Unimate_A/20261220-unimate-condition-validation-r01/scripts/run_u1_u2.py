#!/usr/bin/env python3
"""Stage 3: U1 Full-Lock & U2 Official Interface Control on X-Bot 52 (f60, 30 FPS).

Loads checkpoint, model, and T5 encoder ONCE.
Also writes inputs/mocap_reference/manifest.json indexing the 6 real win60 references.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01")
PRIOR = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
EXP_CKPT_DIR = UNI / "outputs/unimate_uniml3d_f60_v3"
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")
RIG_NAME = "XBot52"
CKPT_SHA = "f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6"
SEEDS = [42, 43]


def rot_angle_deg(q1_wxyz, q2_wxyz) -> np.ndarray:
    shape = q1_wxyz.shape[:-1]
    r1 = Rotation.from_quat(np.asarray(q1_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    r2 = Rotation.from_quat(np.asarray(q2_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    return np.degrees((r1.inv() * r2).magnitude()).reshape(shape)


def build_mocap_ref_manifest():
    cfg = json.loads((PRIOR / "config/experiment_config.json").read_text(encoding="utf-8"))
    ref_dir = EXP / "inputs/mocap_reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for vn, vcfg in cfg["videos"].items():
        lo, hi = vcfg["unimate_window"]
        inter_p = PRIOR / "intermediate" / vn / "unimate_features.npz"
        z = np.load(inter_p)
        anchors_all = [int(x) for x in z["anchor_frames"].tolist()]
        valid_30 = z["valid_30"].astype(bool)
        win_valid = valid_30[lo:hi]
        win_anchors = [a - lo for a in anchors_all if lo <= a < hi]
        out[vn] = {
            "source_experiment": str(PRIOR),
            "unimate_features_npz": str(inter_p),
            "M5_win60_motion_npz": str(PRIOR / "animations" / vn / "M5_direct_ik_win60/motion.npz"),
            "M6_win60_motion_npz": str(PRIOR / "animations" / vn / "M6_linear_win60/motion.npz"),
            "M7_win60_motion_npz": str(PRIOR / "animations" / vn / "M7_smooth_win60/motion.npz"),
            "M2_hist_s42_status": str(PRIOR / "animations" / vn / "M2_unimate_dense_win60_s42/status.json"),
            "M2_hist_s43_status": str(PRIOR / "animations" / vn / "M2_unimate_dense_win60_s43/status.json"),
            "prompt": vcfg["prompt"],
            "primary_limb": vcfg["primary_limb"],
            "init_pose": vcfg["init_pose"],
            "unimate_window": [lo, hi],
            "win_valid_count": int(win_valid.sum()),
            "win_anchors_rel": win_anchors,
            "active_end_effectors": [int(x) for x in z["active_end_effectors"].tolist()],
        }
    (ref_dir / "manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Ref] Wrote {ref_dir / 'manifest.json'} ({len(out)} real win60 refs)", flush=True)


def eval_decoded(feat_out, gt_pos60, gt_lrot60, parents, offsets, bone_lens, recover_pos_ric, recover_pos_rot, recover_anim, positions_global, gt_feat60=None, frame_mask=None):
    ric_pos = recover_pos_ric(feat_out)
    fk_pos_id = recover_pos_rot(feat_out, parents, offsets)
    rec_anim = recover_anim(feat_out, parents, offsets)
    fk_pos_anim = positions_global(rec_anim)
    rec_lrot = rec_anim.rotations.qs

    has_child = np.isin(np.arange(52), parents[1:])
    sl = np.arange(len(feat_out)) if frame_mask is None else np.where(frame_mask)[0]
    ric_rms = float(np.sqrt(np.mean(np.sum((ric_pos[sl] - gt_pos60[sl]) ** 2, axis=-1))))
    fk_id_rms = float(np.sqrt(np.mean(np.sum((fk_pos_id[sl] - gt_pos60[sl]) ** 2, axis=-1))))
    fk_anim_rms = float(np.sqrt(np.mean(np.sum((fk_pos_anim[sl] - gt_pos60[sl]) ** 2, axis=-1))))
    ric_fk_gap = float(np.sqrt(np.mean(np.sum((ric_pos[sl] - fk_pos_id[sl]) ** 2, axis=-1))))
    rot_err = rot_angle_deg(rec_lrot[sl], gt_lrot60[sl])[:, has_child]
    rot_max = float(rot_err.max())
    rot_mean = float(rot_err.mean())
    root_err = float(np.linalg.norm(fk_pos_id[sl, 0] - gt_pos60[sl, 0], axis=-1).max())
    bone_err = float(np.max(np.abs(np.linalg.norm(fk_pos_id[:, 1:] - fk_pos_id[:, parents[1:]], axis=-1) - bone_lens)))
    feat_max = float(np.max(np.abs(feat_out[sl] - gt_feat60[sl]))) if gt_feat60 is not None else None
    return {
        "ric_rms_bu": round(ric_rms, 6),
        "fk_id_rms_bu": round(fk_id_rms, 6),
        "fk_anim_rms_bu": round(fk_anim_rms, 6),
        "ric_fk_gap_bu": round(ric_fk_gap, 6),
        "rot_nonleaf_max_deg": round(rot_max, 4),
        "rot_nonleaf_mean_deg": round(rot_mean, 4),
        "root_pos_max_err_bu": round(root_err, 6),
        "bone_len_max_err_bu": round(bone_err, 6),
        "feat_max_abs_err": round(feat_max, 8) if feat_max is not None else None,
    }, fk_pos_id, fk_pos_anim, ric_pos, rec_lrot


def main():
    build_mocap_ref_manifest()

    os.chdir(UNI)
    sys.path.insert(0, str(UNI))
    import torch
    from accelerate.utils import set_seed
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.inference.generate import generate_samples
    from unimate.inference.motion_inbetweening import build_keep_mask, parse_keep_frames
    from unimate.inference.sample import (
        _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder, _release_gpu
    )
    from unimate.models.factory import create_model
    from unimate.utils.motion_utils import (
        recover_unimate_anim_from_rot,
        recover_unimate_joint_pos_from_ric,
        recover_unimate_joint_pos_from_rot,
    )
    from Animation import positions_global

    ck = EXP_CKPT_DIR / "checkpoints/checkpoint_step_150000.pt"
    h = hashlib.sha256()
    with ck.open("rb") as f:
        for blk in iter(lambda: f.read(2 ** 24), b""):
            h.update(blk)
    assert h.hexdigest() == CKPT_SHA, f"SHA mismatch: {h.hexdigest()}"
    print(f"[Init] Checkpoint SHA verified: {CKPT_SHA[:16]}...", flush=True)

    c = MainConfig.from_json(EXP_CKPT_DIR / "config.json")
    rig = np.load(RIG_COND, allow_pickle=True).item()[RIG_NAME]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    bone_lens = np.linalg.norm(offsets[1:], axis=-1)[None, :]

    dev = torch.device("cuda:0")
    ds = create_skeleton_dataset(c.dataset, c.model, str(EXP_CKPT_DIR / "dataset_stats.npy"))
    assert ds.motion_dataset.add_cond_object(RIG_NAME, rig, "mixamo") == "mixamo"

    syn_manifest = json.loads((EXP / "inputs/synthetic/manifest.json").read_text(encoding="utf-8"))
    sids = list(syn_manifest.keys())

    # Encode prompts ONCE
    enc = _make_text_encoder(c, dev)
    caps = {}
    for sid in sids:
        caps[sid] = _encode_prompt(enc, syn_manifest[sid]["prompt"])
    del enc
    _release_gpu()
    print(f"[Init] Encoded {len(caps)} synthetic prompts, freed T5.", flush=True)

    refs, conds = {}, {}
    for sid in sids:
        ref, cond = create_sample_condition(c, ds, test_case_captions=[(RIG_NAME, syn_manifest[sid]["prompt"], caps[sid])])
        refs[sid] = ref
        conds[sid] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in cond.items()}

    dif, sampler = _build_diffusion(c)
    model = create_model(c.dataset, c.model)
    _load_checkpoint(model, str(ck), c)
    model.to(dev).eval()
    print(f"[Init] Loaded model onto {torch.cuda.get_device_name(0)}", flush=True)

    # ==========================================================
    # U1: FULL LOCK (all 60 frames x 52 joints x 12 channels)
    # ==========================================================
    u1_metrics = {}
    u1_raw = {}
    print("\n=== U1: FULL LOCK (S01-S08 x seeds 42, 43) ===", flush=True)
    for sid in sids:
        z = np.load(EXP / "features/encoded" / f"{sid}.npz")
        feats = z["features"].astype(np.float64)
        norm = z["normalized"].astype(np.float32)
        mean = z["mean"].astype(np.float64)
        std = z["std"].astype(np.float64)
        gt_pos60 = z["gt_global_positions"].astype(np.float64)
        gt_lrot60 = z["gt_local_rotations"].astype(np.float64)

        ref = refs[sid]
        cond = conds[sid]
        x = np.zeros(tuple(ref.shape), dtype=np.float32)
        mask = np.zeros_like(x, dtype=bool)
        x[0, :52, :, :60] = norm.transpose(1, 2, 0)
        mask[0, :52, :, :60] = True

        u1_metrics[sid] = {}
        u1_raw[sid] = {}
        for seed in SEEDS:
            out_dir = EXP / "runs/U1_full_lock" / sid / f"s{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            set_seed(seed)
            with torch.inference_mode():
                g = generate_samples(
                    model, cond, tuple(ref.shape), c.training.diff_model, dif,
                    gen_diffusion=sampler, device=dev, cfg_scale=3,
                    x1_known=torch.from_numpy(x).to(dev),
                    keep_mask=torch.from_numpy(mask).to(dev),
                ).cpu().numpy()
            elapsed = time.monotonic() - t0
            assert np.isfinite(g).all()
            kept_err = float(np.max(np.abs(g[mask] - x[mask])))
            feat_out = g[0, :52, :, :60].transpose(2, 0, 1).astype(np.float64) * std + mean

            m, fk_id, fk_anim, ric, rec_lrot = eval_decoded(
                feat_out, gt_pos60, gt_lrot60, parents, offsets, bone_lens,
                recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot,
                recover_unimate_anim_from_rot, positions_global, gt_feat60=feats,
            )
            m.update({
                "seed": seed,
                "kept_norm_max_err": round(kept_err, 8),
                "elapsed_s": round(elapsed, 3),
                "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2),
                "pass_full_lock": (m["fk_id_rms_bu"] < 1e-4 and m["rot_nonleaf_max_deg"] < 0.1 and kept_err < 1e-4),
            })
            u1_metrics[sid][f"s{seed}"] = m
            u1_raw[sid][seed] = (g, fk_id)
            np.savez_compressed(
                out_dir / "outputs.npz",
                raw_g=g.astype(np.float32),
                x1_known=x.astype(np.float32),
                keep_mask=mask,
                features_denorm=feat_out.astype(np.float32),
                global_positions=fk_id,
                global_positions_anim_orients=fk_anim,
                ric_positions=ric,
                local_rotations=rec_lrot,
                joint_names=np.asarray(names),
                parents=parents,
                tpos_offsets=offsets,
                fps=30,
            )
            print(f"[U1] {sid:28s} s{seed}: kept={kept_err:.2e} fk_id={m['fk_id_rms_bu']:.2e} fk_anim={m['fk_anim_rms_bu']:.2e} rot_max={m['rot_nonleaf_max_deg']:.4f}deg t={elapsed:.1f}s PASS={m['pass_full_lock']}", flush=True)

        # Seed invariance check
        g42, p42 = u1_raw[sid][42]
        g43, p43 = u1_raw[sid][43]
        seed_diff_g = float(np.max(np.abs(g42[:, :52, :, :60] - g43[:, :52, :, :60])))
        seed_diff_pos = float(np.sqrt(np.mean(np.sum((p42 - p43) ** 2, axis=-1))))
        u1_metrics[sid]["seed_invariance"] = {
            "max_abs_diff_raw_g": round(seed_diff_g, 8),
            "fk_rms_diff_bu": round(seed_diff_pos, 8),
        }
        print(f"     -> seed diff: max|g42-g43|={seed_diff_g:.2e} fk_rms={seed_diff_pos:.2e}", flush=True)

    (EXP / "metrics/U1_full_lock.json").write_text(json.dumps(u1_metrics, indent=2), encoding="utf-8")

    # ==========================================================
    # U2: OFFICIAL INTERFACE CONTROL
    # ==========================================================
    # 1) Official --inbetween mask (B, 1, 1, T) via build_keep_mask
    #    - "0,-1" (endpoints only)
    #    - "0,8,16,24,32,40,48,56,-1" (sparse stride-8)
    # 2) Official --motion_edit mask (B, J, 1, 1) keeping non-chain joints fixed
    u2_metrics = {}
    u2_clips = ["S03_left_arm_raise", "S06_right_leg_knee"]
    print("\n=== U2: OFFICIAL INTERFACE CONTROL ===", flush=True)

    # Derive exact non-target joints for motion_edit test
    chain_map = {
        "S03_left_arm_raise": ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"],
        "S06_right_leg_knee": ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"],
    }

    for sid in u2_clips:
        z = np.load(EXP / "features/encoded" / f"{sid}.npz")
        feats = z["features"].astype(np.float64)
        norm = z["normalized"].astype(np.float32)
        mean = z["mean"].astype(np.float64)
        std = z["std"].astype(np.float64)
        gt_pos60 = z["gt_global_positions"].astype(np.float64)
        gt_lrot60 = z["gt_local_rotations"].astype(np.float64)
        ref = refs[sid]
        cond = conds[sid]
        x = np.zeros(tuple(ref.shape), dtype=np.float32)
        x[0, :52, :, :60] = norm.transpose(1, 2, 0)
        u2_metrics[sid] = {}

        # Case A & B: official build_keep_mask (B, 1, 1, T)
        for case_name, spec in [
            ("official_inbetween_endpoints", "0,-1"),
            ("official_inbetween_stride8", "0,8,16,24,32,40,48,56,-1"),
        ]:
            keep_indices = parse_keep_frames(spec)
            motion_lengths = torch.tensor([60], dtype=torch.long, device=dev)
            mask_t, resolved = build_keep_mask(motion_lengths, keep_indices, ref.shape[-1], dev, labels=[sid])
            u2_metrics[sid][case_name] = {}
            for seed in SEEDS:
                out_dir = EXP / "runs/U2_official" / sid / case_name / f"s{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                set_seed(seed)
                with torch.inference_mode():
                    g = generate_samples(
                        model, cond, tuple(ref.shape), c.training.diff_model, dif,
                        gen_diffusion=sampler, device=dev, cfg_scale=3,
                        x1_known=torch.from_numpy(x).to(dev),
                        keep_mask=mask_t,
                    ).cpu().numpy()
                elapsed = time.monotonic() - t0
                mask_np = np.broadcast_to(mask_t.cpu().numpy(), x.shape)
                kept_err = float(np.max(np.abs(g[mask_np][:, :52] if False else (g - x)[mask_np])))
                # Also check only [:52, :, :60]
                kf_mask = np.zeros(60, dtype=bool)
                for idx in resolved:
                    if idx < 60:
                        kf_mask[idx] = True
                nonkf_mask = ~kf_mask
                feat_out = g[0, :52, :, :60].transpose(2, 0, 1).astype(np.float64) * std + mean

                m_kf, fk_id, fk_anim, ric, rec_lrot = eval_decoded(
                    feat_out, gt_pos60, gt_lrot60, parents, offsets, bone_lens,
                    recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot,
                    recover_unimate_anim_from_rot, positions_global, gt_feat60=feats, frame_mask=kf_mask,
                )
                m_nkf, *_ = eval_decoded(
                    feat_out, gt_pos60, gt_lrot60, parents, offsets, bone_lens,
                    recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot,
                    recover_unimate_anim_from_rot, positions_global, gt_feat60=feats, frame_mask=nonkf_mask,
                )
                u2_metrics[sid][case_name][f"s{seed}"] = {
                    "mask_shape": list(mask_t.shape),
                    "resolved_frames": resolved,
                    "kept_norm_max_err": round(kept_err, 8),
                    "elapsed_s": round(elapsed, 3),
                    "keyframe": m_kf,
                    "non_keyframe": m_nkf,
                }
                np.savez_compressed(
                    out_dir / "outputs.npz",
                    raw_g=g.astype(np.float32),
                    keep_mask_raw=mask_t.cpu().numpy(),
                    features_denorm=feat_out.astype(np.float32),
                    global_positions=fk_id,
                    ric_positions=ric,
                    local_rotations=rec_lrot,
                    joint_names=np.asarray(names),
                    parents=parents,
                    tpos_offsets=offsets,
                    fps=30,
                )
                print(f"[U2] {sid:20s} {case_name:30s} s{seed}: kf_fk={m_kf['fk_id_rms_bu']:.4f} kf_rot={m_kf['rot_nonleaf_max_deg']:.3f}deg | nkf_fk={m_nkf['fk_id_rms_bu']:.4f} nkf_gap={m_nkf['ric_fk_gap_bu']:.4f} t={elapsed:.1f}s", flush=True)

        # Case C: official --motion_edit style mask (B, J, 1, 1)
        # Keep all joints EXCEPT target chain + its HML child slots (so target chain is free to be generated)
        chain_idxs = set(names.index(f"mixamorig:{n}") for n in chain_map[sid])
        child_slots = {j for j in range(1, 52) if int(parents[j]) in chain_idxs}
        free_joints = chain_idxs | child_slots
        mask_j = torch.ones((1, ref.shape[1], 1, 1), dtype=torch.bool, device=dev)
        for fj in free_joints:
            mask_j[0, fj, 0, 0] = False
        # Note: keep padded joints >52 False (ignored anyway)
        mask_j[0, 52:, 0, 0] = False
        u2_metrics[sid]["official_motion_edit_joint_mask"] = {}
        for seed in SEEDS:
            out_dir = EXP / "runs/U2_official" / sid / "official_motion_edit_joint_mask" / f"s{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            set_seed(seed)
            with torch.inference_mode():
                g = generate_samples(
                    model, cond, tuple(ref.shape), c.training.diff_model, dif,
                    gen_diffusion=sampler, device=dev, cfg_scale=3,
                    x1_known=torch.from_numpy(x).to(dev),
                    keep_mask=mask_j,
                ).cpu().numpy()
            elapsed = time.monotonic() - t0
            feat_out = g[0, :52, :, :60].transpose(2, 0, 1).astype(np.float64) * std + mean
            m_all, fk_id, fk_anim, ric, rec_lrot = eval_decoded(
                feat_out, gt_pos60, gt_lrot60, parents, offsets, bone_lens,
                recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot,
                recover_unimate_anim_from_rot, positions_global, gt_feat60=feats,
            )
            kept_joints = [j for j in range(52) if j not in free_joints]
            kept_fk_rms = float(np.sqrt(np.mean(np.sum((fk_id[:, kept_joints] - gt_pos60[:, kept_joints]) ** 2, axis=-1))))
            free_fk_rms = float(np.sqrt(np.mean(np.sum((fk_id[:, sorted(chain_idxs)] - gt_pos60[:, sorted(chain_idxs)]) ** 2, axis=-1))))
            u2_metrics[sid]["official_motion_edit_joint_mask"][f"s{seed}"] = {
                "mask_shape": list(mask_j.shape),
                "n_kept_joints": len(kept_joints),
                "free_joints": [names[j] for j in sorted(free_joints)],
                "kept_joints_fk_rms_bu": round(kept_fk_rms, 6),
                "free_chain_fk_rms_bu": round(free_fk_rms, 6),
                "all": m_all,
                "elapsed_s": round(elapsed, 3),
            }
            np.savez_compressed(
                out_dir / "outputs.npz",
                raw_g=g.astype(np.float32),
                keep_mask_raw=mask_j.cpu().numpy(),
                features_denorm=feat_out.astype(np.float32),
                global_positions=fk_id,
                ric_positions=ric,
                local_rotations=rec_lrot,
                joint_names=np.asarray(names),
                parents=parents,
                tpos_offsets=offsets,
                fps=30,
            )
            print(f"[U2] {sid:20s} official_motion_edit_joint_mask s{seed}: kept_fk={kept_fk_rms:.4f} free_fk={free_fk_rms:.4f} gap={m_all['ric_fk_gap_bu']:.4f} t={elapsed:.1f}s", flush=True)

    (EXP / "metrics/U2_official.json").write_text(json.dumps(u2_metrics, indent=2), encoding="utf-8")
    print("\n=== U1 + U2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
