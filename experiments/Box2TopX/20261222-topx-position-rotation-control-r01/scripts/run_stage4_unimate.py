#!/usr/bin/env python3
"""Stage 4 (U1): Honest UniMate HML-12 baseline on decoupled position/rotation conditions!

Strictly runs in the `unimate` conda environment using existing UniMate weights and
`common_refinement.py` encoder/decoder/sampler.

Key honesty rules:
  - C1 (pos+rot), C2 (pos_only), C3_root (rot_only+root), C4 (partial_pos), C6 (noisy_missing_pos)
    are tested directly via HML-12 channel masks on 4 representative clips (`S03`, `S09`, `N08`, `N11`),
    with ZERO GT-rotation leakage in C2/C4/C6!
  - C5 (limb dir + sparse pos) is NOT natively supported in HML-12 (no limb-direction vector channel)
    and is explicitly recorded as `UNSUPPORTED_NO_LIMB_DIR_CHANNEL`.
  - Records BOTH `direct_pos_rms` (from UniMate `0:3` RIFKE pos channel!) and `fk_pos_rms`
    (from UniMate `3:9` HML rot6d decoded via FK), plus `direct_minus_fk_rms` and `rot_err_deg`!
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
UNI = ROOT / "unimate/UniMate_Local/UniMate"
EXP_CKPT_DIR = UNI / "outputs/unimate_uniml3d_f60_v3"
RIG_COND = ROOT / "experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy"
UNI_SCRIPTS = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts"
PREV_TOPX_SCRIPTS = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-position-rotation-control-r01"
CKPT_SHA = "f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6"

sys.path.insert(0, str(UNI_SCRIPTS))
sys.path.insert(0, str(PREV_TOPX_SCRIPTS))
sys.path.insert(0, str(EXP / "scripts"))

from common_refinement import (  # noqa: E402
    child_slots_of,
    encode_poses_to_unimate,
    fk_52,
    reflow_sample_ode,
)
from pos_rot_control_lib import (  # noqa: E402
    FOREARM_L,
    HAND_L,
    build_decoupled_condition,
    eval_pos_rot_metrics,
)
from box2topx_adapter import load_xbot52_rig  # noqa: E402

CLIPS = [
    ("synthetic", "S03_left_arm_raise", "a person raises their left arm out to the side", None),
    ("synthetic", "S09_forearm_axial_twist", "a person rotates their left forearm around its axis", [(FOREARM_L, HAND_L)]),
    ("d3", "N08_walk_turn", "a person walks forward and turns to the left", None),
    ("d3", "N11_wave_left", "a person waves hello with their left arm", [(FOREARM_L, HAND_L)]),
]


def pad_61(arr):
    return np.concatenate([arr, arr[-1:]], axis=0)


def main():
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
        _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder, _release_gpu,
    )
    from unimate.models.factory import create_model
    from unimate.utils.motion_utils import (
        compute_rots_from_tpos, compute_unimate_motion_feats,
        recover_unimate_anim_from_rot, recover_unimate_joint_pos_from_ric,
    )

    ck = EXP_CKPT_DIR / "checkpoints/checkpoint_step_150000.pt"
    h = hashlib.sha256()
    with ck.open("rb") as f:
        for blk in iter(lambda: f.read(2 ** 24), b""):
            h.update(blk)
    assert h.hexdigest() == CKPT_SHA

    c = MainConfig.from_json(EXP_CKPT_DIR / "config.json")
    rig_u = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    names = list(rig_u["joint_names"])
    parents = np.asarray(rig_u["parents"], dtype=np.int32)
    offsets = np.asarray(rig_u["tpos_offsets"], dtype=np.float64)
    face = [names.index("mixamorig:RightUpLeg"), names.index("mixamorig:LeftUpLeg")]
    stats = np.load(EXP_CKPT_DIR / "dataset_stats.npy", allow_pickle=True).item()["mixamo"]
    mean = np.tile(stats["mean_local"], (52, 1)).astype(np.float64)
    mean[0] = stats["mean_root"]
    std = np.tile(stats["std_local"], (52, 1)).astype(np.float64)
    std[0] = stats["std_root"]

    rig_t, _, _ = load_xbot52_rig()
    dev = torch.device("cuda:0")
    ds = create_skeleton_dataset(c.dataset, c.model, str(EXP_CKPT_DIR / "dataset_stats.npy"))
    assert ds.motion_dataset.add_cond_object("XBot52", rig_u, "mixamo") == "mixamo"

    enc = _make_text_encoder(c, dev)
    caps = {cid: _encode_prompt(enc, prompt) for _, cid, prompt, _ in CLIPS}
    del enc
    _release_gpu()

    refs, conds = {}, {}
    for _, cid, prompt, _ in CLIPS:
        ref, cond = create_sample_condition(c, ds, test_case_captions=[("XBot52", prompt, caps[cid])])
        refs[cid] = tuple(ref.shape)
        conds[cid] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in cond.items()}

    dif, sampler = _build_diffusion(c)
    model = create_model(c.dataset, c.model)
    _load_checkpoint(model, str(ck), c)
    model.to(dev).eval()
    sample_model = ClassifierFreeSampleModel(model, cfg_scale=3)
    print(f"[U1 UniMate] Loaded model on {torch.cuda.get_device_name(0)}", flush=True)

    rows = []
    t_all0 = time.perf_counter()
    for ds_type, cid, prompt, axial in CLIPS:
        z = np.load(EXP / "inputs" / ds_type / f"{cid}.npz")
        gp = z["global_positions"][:60].astype(np.float64)
        lq = z["local_rotations"][:60].astype(np.float64)
        obs_f = list(range(60))
        sh = refs[cid]
        _, J_pad, D, T_pad = sh

        # Explicitly record C5 unsupported status
        rows.append({
            "dataset": ds_type, "clip": cid, "density": "dense60", "cond_id": "C5", "seed": 42,
            "method": "U1_UniMate", "status": "UNSUPPORTED_NO_LIMB_DIR_CHANNEL",
            "direct_pos_rms": float("nan"), "fk_pos_rms": float("nan"), "rc_fk_pos_rms": float("nan"),
            "direct_minus_fk_rms": float("nan"), "obs_direct_rms": float("nan"), "obs_fk_rms": float("nan"),
            "rot_err_deg": float("nan"), "swing_err_deg": float("nan"), "twist_err_deg": float("nan"),
            "root_drift_3d": float("nan"), "bone_len_max_err": float("nan"), "jerk_p95": float("nan"),
            "elapsed_s": 0.0, "peak_vram_mb": 0.0,
        })

        for cond_id in ("C1", "C2", "C3_root", "C4", "C6"):
            # Build STRICT ZERO-LEAKAGE decoupled condition (exact same obs/noise/IK as TopX!)
            cp = build_decoupled_condition(
                cond_id=cond_id, obs_frames=obs_f, gt_global_pos=gp, gt_local_quat=lq,
                rig=rig_t, noise_sigma=0.03, missing_prob=0.20, seed=42,
            )
            # Encode sanitized observed sequence (ZERO GT-rot leakage in C2/C4/C6!)
            _, norm_src, _ = encode_poses_to_unimate(
                pad_61(cp["b3_pchip_quat"]), pad_61(cp["b3_pchip_root"]), parents, offsets, mean, std,
                Animation, Quaternions, positions_global, get_root_facing_quat,
                compute_rots_from_tpos, compute_unimate_motion_feats, apply_normalization, face,
            )
            # For C2/C4/C6: overwrite ONLY 0:3 RIFKE pos directly with exact observed positions!
            # Wait: encoding `gt` is ONLY safe for `C1`; for `C2/C4/C6`, we compute RIFKE from `san_pos`
            # using Hips position & facing from zero-leakage `b3_pchip` (no GT rotations ever touched!).
            _, norm_gt_c1, _ = (None, None, None)
            if cond_id == "C1":
                _, norm_gt_c1, _ = encode_poses_to_unimate(
                    pad_61(lq), pad_61(gp[:, 0]), parents, offsets, mean, std,
                    Animation, Quaternions, positions_global, get_root_facing_quat,
                    compute_rots_from_tpos, compute_unimate_motion_feats, apply_normalization, face,
                )
                norm_use = norm_gt_c1
            elif cond_id == "C3_root":
                # Pure rotations + root position (exact observed rotations, no non-root GT pos!)
                norm_use = norm_src
            else:
                # C2 / C4 / C6: encode zero-leakage IK positions (NO GT rotations!)
                # For C2/C6, overwrite pos channels 0:3 on masked joints directly from `san_pos` relative to root!
                # Note: facing of root in `norm_src` comes strictly from zero-leakage pelvis IK.
                norm_use = norm_src.copy()
                raw_src = norm_src * std + mean
                p_init_fk = fk_52(pad_61(cp["b3_pchip_quat"]), pad_61(cp["b3_pchip_root"]), offsets, parents)
                facing_q = get_root_facing_quat(p_init_fk, face, body_axis=False)[:60]
                for t in range(60):
                    # Convert san_pos[t] - root[t] into root-facing frame
                    for j in range(1, 52):
                        if cp["pos_mask"][t, j] and np.all(np.isfinite(cp["san_pos"][t, j])):
                            dvec = cp["san_pos"][t, j] - cp["san_pos"][t, 0]
                            qinv = (-facing_q[t])
                            rel = qinv * dvec
                            raw_src[t, j, 0:3] = np.asarray(rel, dtype=np.float64).reshape(3)
                norm_use = apply_normalization(raw_src, mean, std).astype(np.float32)

            # Build exact HML-12 boolean mask (NO vel 9:12 leaking channels!)
            mask_np = np.zeros(sh, dtype=bool)
            # Lock padding slots (unused)
            if T_pad > 60:
                mask_np[0, :52, :, 60:] = True
            for t in range(60):
                for j in range(52):
                    if cp["pos_mask"][t, j]:
                        mask_np[0, j, 0:3, t] = True
                # Map parent joint's observed rotation to HML child rotation slot(s)!
                obs_rot_parents = np.where(cp["rot_mask"][t])[0].tolist()
                if obs_rot_parents:
                    slots = child_slots_of(obs_rot_parents, parents)
                    for s in slots:
                        mask_np[0, s, 3:9, t] = True
                if cond_id == "C1":
                    mask_np[0, :52, 0:9, t] = True

            x1_np = np.zeros(sh, dtype=np.float32)
            x1_np[0, :52, :, :60] = norm_use.transpose(1, 2, 0)
            x1_t = torch.from_numpy(x1_np).to(dev)
            m_t = torch.from_numpy(mask_np).to(dev)

            set_seed(42)
            eps = torch.randn(sh, device=dev)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            with torch.inference_mode():
                g = reflow_sample_ode(
                    sample_model, sampler.transport, conds[cid], x1_t, m_t, eps, eps,
                    t_start=0.0, base_steps=50, device=dev,
                ).cpu().numpy()
            elapsed = time.monotonic() - t0
            vram = torch.cuda.max_memory_allocated() / 1e6

            feat_out = g[0, :52, :, :60].transpose(2, 0, 1).astype(np.float64) * std + mean
            anim_fk = recover_unimate_anim_from_rot(feat_out, parents, offsets)
            p_fk = positions_global(anim_fk)
            q_fk = anim_fk.rotations.qs
            p_ric = recover_unimate_joint_pos_from_ric(feat_out)

            # Re-align root origin for fair comparison with gp (UniMate starts at XZ=0)
            r_shift = gp[0:1, 0:1, [0, 2]] - p_fk[0:1, 0:1, [0, 2]]
            p_fk_al = p_fk.copy()
            p_ric_al = p_ric.copy()
            p_fk_al[..., [0, 2]] += r_shift
            p_ric_al[..., [0, 2]] += r_shift

            mm = eval_pos_rot_metrics(
                pred_pos_fk=p_fk_al, pred_pos_direct=p_ric_al, pred_local_q=q_fk,
                ref_pos=gp, ref_local_q=lq, rig=rig_t,
                pos_mask=cp["pos_mask"], rot_mask=cp["rot_mask"], obs_frames=obs_f,
                axial_joints=axial,
            )
            rows.append({
                "dataset": ds_type, "clip": cid, "density": "dense60", "cond_id": cond_id, "seed": 42,
                "method": "U1_UniMate", "status": "DONE",
                "elapsed_s": round(elapsed, 2), "peak_vram_mb": round(vram, 1),
                **{k: mm[k] for k in ["direct_pos_rms", "fk_pos_rms", "rc_fk_pos_rms", "direct_minus_fk_rms",
                                       "obs_direct_rms", "obs_fk_rms", "rot_err_deg", "swing_err_deg",
                                       "twist_err_deg", "root_drift_3d", "bone_len_max_err", "jerk_p95"]},
            })
            print(f"  [U1] {cid} | {cond_id:7s} | dir={mm['direct_pos_rms']:.4f} fk={mm['fk_pos_rms']:.4f} gap={mm['direct_minus_fk_rms']:.4f} rot={mm['rot_err_deg']:.1f}° | {elapsed:.1f}s", flush=True)

    mdir = EXP / "metrics"
    csv_p = mdir / "stage4_unimate_results.csv"
    keys = list(rows[0].keys())
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    (mdir / "stage4_unimate_results.json").write_text(json.dumps({"rows": rows, "total_elapsed_s": round(time.perf_counter()-t_all0, 2)}, indent=2), encoding="utf-8")
    print(f"[U1 UniMate] DONE in {time.perf_counter()-t_all0:.1f}s -> {csv_p}", flush=True)


if __name__ == "__main__":
    main()
