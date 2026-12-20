#!/usr/bin/env python3
"""Batch-run Box2UniMate_A (M2 Dense & M3 Sparse) for ALL 6 videos, win60 + full, seeds 42 & 43.

Loads checkpoint, model, and T5 encoder ONCE for fast, reproducible execution!
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
EXP_CKPT_DIR = UNI / "outputs/unimate_uniml3d_f60_v3"
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")
RIG_NAME = "XBot52"
CKPT_SHA = "f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=Path, required=True)
    p.add_argument("--videos", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=[42, 43])
    args = p.parse_args()

    os.chdir(UNI)
    sys.path.insert(0, str(UNI))
    import torch
    from accelerate.utils import set_seed
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.inference.generate import generate_samples
    from unimate.inference.sample import (
        _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder, _release_gpu
    )
    from unimate.models.factory import create_model
    from unimate.utils.motion_utils import recover_unimate_anim_from_rot
    from Animation import positions_global

    cfg_exp = json.loads((args.exp_dir / "config/experiment_config.json").read_text(encoding="utf-8"))
    video_names = args.videos if args.videos else list(cfg_exp["videos"].keys())

    # Verify checkpoint SHA once
    ck = EXP_CKPT_DIR / "checkpoints/checkpoint_step_150000.pt"
    h = hashlib.sha256()
    with ck.open("rb") as f:
        for blk in iter(lambda: f.read(2 ** 24), b""):
            h.update(blk)
    assert h.hexdigest() == CKPT_SHA, f"Checkpoint SHA mismatch: {h.hexdigest()}"
    print(f"[UniMate Batch] Checkpoint SHA verified: {CKPT_SHA[:16]}...", flush=True)

    c = MainConfig.from_json(EXP_CKPT_DIR / "config.json")
    rig = np.load(RIG_COND, allow_pickle=True).item()[RIG_NAME]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    root_idx = names.index("mixamorig:Hips")

    dev = torch.device("cuda:0")
    ds = create_skeleton_dataset(c.dataset, c.model, str(EXP_CKPT_DIR / "dataset_stats.npy"))
    assert ds.motion_dataset.add_cond_object(RIG_NAME, rig, "mixamo") == "mixamo"

    # Encode all prompts ONCE with T5, then free T5 from VRAM
    enc = _make_text_encoder(c, dev)
    caps = {}
    for vn in video_names:
        pr = cfg_exp["videos"][vn]["prompt"]
        caps[vn] = _encode_prompt(enc, pr)
    del enc
    _release_gpu()
    print(f"[UniMate Batch] Encoded {len(caps)} prompts, freed T5.", flush=True)

    # Pre-build condition dict per video
    conds = {}
    refs = {}
    for vn in video_names:
        pr = cfg_exp["videos"][vn]["prompt"]
        ref, cond = create_sample_condition(c, ds, test_case_captions=[(RIG_NAME, pr, caps[vn])])
        refs[vn] = ref
        conds[vn] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in cond.items()}

    # Load diffusion model ONCE
    dif, sampler = _build_diffusion(c)
    model = create_model(c.dataset, c.model)
    _load_checkpoint(model, str(ck), c)
    model.to(dev).eval()
    print(f"[UniMate Batch] Loaded model onto {torch.cuda.get_device_name(0)}.", flush=True)

    total_jobs = len(video_names) * 2 * 2 * len(args.seeds)
    done = 0
    for vn in video_names:
        vcfg = cfg_exp["videos"][vn]
        prompt = vcfg["prompt"]
        win_lo, win_hi = vcfg["unimate_window"]
        nb_frames = int(vcfg["nb_frames"])
        inter = np.load(args.exp_dir / "intermediate" / vn / "unimate_features.npz")
        feats = inter["features"].astype(np.float32)
        norm_all = inter["normalized"].astype(np.float32)
        mean = inter["mean"].astype(np.float32)
        std = inter["std"].astype(np.float32)
        valid_30 = inter["valid_30"].astype(bool)
        anchors_30 = set(int(x) for x in inter["anchor_frames"].tolist())
        active_ee = inter["active_end_effectors"].astype(int).tolist()
        can_pos = inter["canonical_global_positions"].astype(np.float64)
        n_feat = feats.shape[0]
        ref = refs[vn]
        cond = conds[vn]

        for scope in ("win60", "full"):
            if scope == "win60":
                start_list = [win_lo]
                target_end = min(n_feat, win_lo + 60)
                desired_poses = win_hi - win_lo
                ref_pos = can_pos[win_lo:win_lo + desired_poses]
                src_idx_out = np.arange(win_lo, win_lo + desired_poses)
            else:
                start_list = []
                lo = 0
                while True:
                    start_list.append(lo)
                    if lo + 60 >= n_feat:
                        break
                    lo += 45
                target_end = n_feat
                desired_poses = nb_frames
                ref_pos = can_pos[:desired_poses]
                src_idx_out = np.arange(desired_poses)

            for mode in ("dense", "sparse"):
                for seed in args.seeds:
                    done += 1
                    tag = f"{'M2_unimate_dense' if mode == 'dense' else 'M3_unimate_sparse'}_{scope}_s{seed}"
                    out_dir = args.exp_dir / "animations" / vn / tag
                    out_dir.mkdir(parents=True, exist_ok=True)
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.monotonic()
                    set_seed(seed)

                    parts = []
                    win_meta = []
                    for lo in start_list:
                        end = min(lo + 60, target_end)
                        count = end - lo
                        x = np.zeros(tuple(ref.shape), dtype=np.float32)
                        mask = np.zeros_like(x, dtype=bool)
                        x[0, :52, :, :count] = norm_all[lo:end].transpose(1, 2, 0)
                        if count < 60:
                            x[0, :52, :, count:] = x[0, :52, :, count - 1, None]
                        mask[0, root_idx, [1, 3, 4, 5, 6, 7, 8], :count] = True
                        elig = [t_rel for t_rel in range(count) if valid_30[lo + t_rel]]
                        if mode == "dense":
                            chosen = elig
                        else:
                            chosen = [t_rel for t_rel in elig if (lo + t_rel) in anchors_30]
                            if not chosen and elig:
                                chosen = [elig[0], elig[-1]]
                        if chosen:
                            for ee in active_ee:
                                mask[0, ee, :3, chosen] = True
                        if count < 60:
                            mask[0, :52, :, count:] = True

                        with torch.inference_mode():
                            g = generate_samples(
                                model, cond, tuple(ref.shape), c.training.diff_model, dif,
                                gen_diffusion=sampler, device=dev, cfg_scale=3,
                                x1_known=torch.from_numpy(x).to(dev),
                                keep_mask=torch.from_numpy(mask).to(dev),
                            ).cpu().numpy()
                        assert np.isfinite(g).all()
                        kept_err = float(np.max(np.abs(g[mask] - x[mask])))
                        assert kept_err < 1e-4, kept_err
                        feat_out = g[0, :52, :, :count].transpose(2, 0, 1) * std + mean
                        parts.append((lo, end, feat_out))
                        win_meta.append({
                            "start": lo, "end": end, "count": count,
                            "n_constrained_frames": len(chosen),
                            "anchors": [lo + t_rel for t_rel in chosen],
                            "kept_error": kept_err,
                        })
                        np.savez_compressed(out_dir / f"window_{lo:03d}.npz", features=feat_out, mask=mask[:, :52, :, :count])

                    stitched = parts[0][2].copy()
                    seam_frames = []
                    cur_end = parts[0][1]
                    for lo, end, arr in parts[1:]:
                        drop = max(0, cur_end - lo)
                        if drop < len(arr):
                            seam_frames.append(len(stitched))
                            stitched = np.concatenate([stitched, arr[drop:]], axis=0)
                            cur_end = end

                    anim = recover_unimate_anim_from_rot(stitched, parents, offsets)
                    pos = positions_global(anim)
                    lrot = anim.rotations.qs
                    while len(pos) < desired_poses:
                        pos = np.concatenate([pos, pos[-1:]], axis=0)
                        lrot = np.concatenate([lrot, lrot[-1:]], axis=0)
                    pos = pos[:desired_poses]
                    lrot = lrot[:desired_poses]

                    # Compute exact RIC-vs-FK divergence on constrained end effectors (root-relative!)
                    T_cmp = min(len(stitched), desired_poses - 1)
                    ric_cond = np.stack([feats[src_idx_out[:T_cmp], ee, :3] for ee in active_ee], axis=1)
                    ric_out = np.stack([stitched[:T_cmp, ee, :3] for ee in active_ee], axis=1)
                    fk_rel = np.stack([pos[:T_cmp, ee] - pos[:T_cmp, root_idx] for ee in active_ee], axis=1)
                    ref_rel = np.stack([ref_pos[:T_cmp, ee] - ref_pos[:T_cmp, root_idx] for ee in active_ee], axis=1)
                    ric_fk_rms = float(np.sqrt(np.mean(np.sum((fk_rel - ref_rel) ** 2, axis=-1))))
                    ric_cond_rms = float(np.sqrt(np.mean(np.sum((ric_out - ric_cond) ** 2, axis=-1))))

                    np.savez_compressed(
                        out_dir / "motion.npz",
                        global_positions=pos,
                        local_rotations=lrot,
                        joint_names=np.asarray(names),
                        parents=parents,
                        tpos_offsets=offsets,
                        fps=30,
                        source_indices=src_idx_out,
                        seam_frames=np.asarray(seam_frames, dtype=np.int32),
                    )
                    elapsed = time.monotonic() - t0
                    meta = {
                        "video": vn, "mode": mode, "scope": scope, "seed": seed,
                        "prompt": prompt, "n_poses": int(len(pos)),
                        "active_ee": [names[i] for i in active_ee],
                        "seam_frames": seam_frames,
                        "ric_channel_rms_vs_input": round(ric_cond_rms, 6),
                        "fk_root_rel_rms_vs_input": round(ric_fk_rms, 6),
                        "elapsed_s": round(elapsed, 3),
                        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
                        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
                        "windows": win_meta,
                    }
                    (out_dir / "status.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                    print(f"[{done:02d}/{total_jobs}] {vn} {tag}: ric={ric_cond_rms:.5f} fk={ric_fk_rms:.5f} t={elapsed:.1f}s vram={meta['peak_allocated_mib']:.0f}MiB", flush=True)

    print("=== ALL UNIMATE BATCH COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
