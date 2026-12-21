#!/usr/bin/env python3
"""Stage 4: Motion Constraint Ablations (A0-A5) x (Dense, Sparse) x (seeds 42, 43)
on BOTH synthetic digital GT (S01-S08) and real win60 MoCap/IK references (6 videos).

Features:
- Programmatically derives exact HML rotation child-slots from `parents` array.
- Batches A0-A5 (B=6) per (clip, density, seed) using paired noise `eps`
  (identical Euler ODE math to official `inbetween_sample_ode`, 50 steps, cfg_scale=3).
- Never modifies generated rotations post-hoc.
- Saves raw `g`, denormalized `features`, `keep_mask`, FK outputs, and per-run metrics.
"""
import argparse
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

ABLATIONS = ["A0", "A1", "A2", "A3", "A4", "A5"]

# Exact limb chain definitions (matches Mixamo X-Bot 52 skeleton hierarchy)
CHAIN_BY_LIMB = {
    "left_arm": ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"],
    "right_arm": ["RightShoulder", "RightArm", "RightForeArm", "RightHand"],
    "right_leg": ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"],
    "left_leg": ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"],
    "both_arms": [
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    ],
    "root": ["Hips", "Spine", "RightUpLeg", "LeftUpLeg"],
    "root_yaw": ["Hips", "Spine", "RightUpLeg", "LeftUpLeg"],
}

EE_BY_LIMB = {
    "left_arm": ["LeftHand"],
    "right_arm": ["RightHand"],
    "right_leg": ["RightFoot"],
    "left_leg": ["LeftFoot"],
    "both_arms": ["LeftHand", "RightHand"],
    "root": ["LeftHand", "RightHand"],
    "root_yaw": ["LeftHand", "RightHand"],
}


def rot_angle_deg(q1_wxyz, q2_wxyz) -> np.ndarray:
    shape = q1_wxyz.shape[:-1]
    r1 = Rotation.from_quat(np.asarray(q1_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    r2 = Rotation.from_quat(np.asarray(q2_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    return np.degrees((r1.inv() * r2).magnitude()).reshape(shape)


def child_slots_of(joint_idxs, parents):
    jset = set(int(j) for j in joint_idxs)
    return sorted({j for j in range(1, len(parents)) if int(parents[j]) in jset})


def build_ablation_mask(ablation, shape, names, parents, root_idx, chain_idxs, ee_idxs, frame_idxs, n_valid=60):
    """Build exact (J, D, T) bool mask for one ablation.

    HML convention (verified in INTERFACE_AUDIT.md):
      - features[t, j, 0:3]: RIFKE root-relative position (root [0,2] = XZ vel, [1] = Y height)
      - features[t, j, 3:9]: rotation_6d of parents[j] for j >= 1; root facing quat for j == 0 (IGNORED by FK!)
      - features[t, j, 9:12]: local velocity
      - Actual root (Hips) rotation is decoded as chordal mean of Hips' direct children: [1, 2, 3].
    """
    J, D, T = shape
    m = np.zeros((J, D, T), dtype=bool)
    f = np.asarray(frame_idxs, dtype=int)
    all_valid = np.arange(n_valid, dtype=int)

    hips_rot_slots = child_slots_of([root_idx], parents)
    chain_rot_slots = child_slots_of(chain_idxs, parents)

    # Always lock root [1, 3..8] on all valid frames (exact historical baseline convention)
    m[root_idx, [1, 3, 4, 5, 6, 7, 8], :] = False
    for ch in (1, 3, 4, 5, 6, 7, 8):
        m[root_idx, ch, all_valid] = True

    if ablation == "A0":
        # Historical Box2UniMate_A: root [1,3..8] + end-effector pos [0:3] only
        for ee in ee_idxs:
            m[ee, 0:3, f] = True

    elif ablation == "A1":
        # Chain positions [0:3] + root (tests whether fuller positions alone fix FK)
        for j in chain_idxs:
            m[j, 0:3, f] = True

    elif ablation == "A2":
        # Chain rotations (via HML child slots!) + Hips child rot slots + root
        for s in hips_rot_slots:
            m[s, 3:9, all_valid] = True
        for s in chain_rot_slots:
            m[s, 3:9, f] = True

    elif ablation == "A3":
        # Chain pos + rot + Hips rot slots + root (union of A1 and A2)
        for j in chain_idxs:
            m[j, 0:3, f] = True
        for s in hips_rot_slots:
            m[s, 3:9, all_valid] = True
        for s in chain_rot_slots:
            m[s, 3:9, f] = True

    elif ablation == "A4":
        # A3 + velocities (chain [9:12] + root [0, 2, 9, 10, 11])
        for j in chain_idxs:
            m[j, 0:3, f] = True
            m[j, 9:12, f] = True
        for s in hips_rot_slots:
            m[s, 3:9, all_valid] = True
        for s in chain_rot_slots:
            m[s, 3:9, f] = True
        for ch in (0, 2, 9, 10, 11):
            m[root_idx, ch, all_valid] = True

    elif ablation == "A5":
        # A3 + non-target joint pose constraints (all other joints pos [0:3] & HML rot [3:9] locked on f)
        chain_set = set(chain_idxs)
        non_chain_pos = [j for j in range(52) if j not in chain_set]
        non_chain_rot = [j for j in range(1, 52) if int(parents[j]) not in chain_set]
        for j in chain_idxs:
            m[j, 0:3, f] = True
        for s in hips_rot_slots:
            m[s, 3:9, all_valid] = True
        for s in chain_rot_slots:
            m[s, 3:9, f] = True
        for j in non_chain_pos:
            m[j, 0:3, f] = True
        for s in non_chain_rot:
            m[s, 3:9, f] = True
    else:
        raise ValueError(ablation)

    # Pad frames beyond n_valid if any
    if n_valid < T:
        m[:52, :, n_valid:] = True
    return m


def ode_sample_with_eps(sample_model, transport, cond, x1_known, keep_mask, eps, num_steps=50, device=None):
    """Exact replica of official `inbetween_sample_ode` accepting explicit `eps` for paired-noise batching."""
    import torch
    t0, t1 = transport.check_interval(
        transport.train_eps,
        transport.sample_eps,
        sde=False, eval=True, reverse=False, last_step_size=0.0,
    )
    x = eps.clone()

    def _replace(x_t, t_scalar):
        t_blend = (1.0 - t_scalar) * eps + t_scalar * x1_known
        return torch.where(keep_mask, t_blend, x_t)

    x = _replace(x, t0)
    ts = torch.linspace(t0, t1, num_steps + 1, device=device)
    for i in range(num_steps):
        t_cur = ts[i]
        t_next = ts[i + 1]
        dt = t_next - t_cur
        t_batch = torch.full((x.size(0),), t_cur.item(), device=device, dtype=x.dtype)
        v = sample_model(x, t_batch, cond=cond)
        x = x + dt * v
        x = _replace(x, t_next)
    return x


def compute_metrics(
    feat_out, ref_pos, ref_lrot, ref_feat,
    parents, offsets, bone_lens, root_idx, chain_idxs, ee_idxs,
    kf_frames, is_idle, recover_pos_ric, recover_pos_rot, recover_anim, positions_global
):
    T = len(feat_out)
    ric_pos = recover_pos_ric(feat_out)
    fk_pos = recover_pos_rot(feat_out, parents, offsets)
    rec_anim = recover_anim(feat_out, parents, offsets)
    rec_lrot = rec_anim.rotations.qs

    # Root-relative positions for fair body-pose evaluation (separates root drift from limb error)
    fk_rel = fk_pos - fk_pos[:, root_idx:root_idx + 1]
    ref_rel = ref_pos[:T] - ref_pos[:T, root_idx:root_idx + 1]
    ric_rel = ric_pos - ric_pos[:, root_idx:root_idx + 1]

    has_child = np.isin(np.arange(52), parents[1:])
    non_chain = [j for j in range(52) if j not in set(chain_idxs) and j != root_idx]

    kf_mask = np.zeros(T, dtype=bool)
    for k in kf_frames:
        if 0 <= k < T:
            kf_mask[k] = True
    nkf_mask = ~kf_mask

    def rms_err(a, b, sl, js=None):
        if not np.any(sl):
            return None
        da = a[sl] if js is None else a[sl][:, js]
        db = b[sl] if js is None else b[sl][:, js]
        return round(float(np.sqrt(np.mean(np.sum((da - db) ** 2, axis=-1)))), 6)

    def rot_err_deg(sl, js=None):
        if not np.any(sl):
            return None
        jlist = np.where(has_child)[0] if js is None else [j for j in js if has_child[j]]
        if len(jlist) == 0:
            return None
        err = rot_angle_deg(rec_lrot[sl][:, jlist], ref_lrot[:T][sl][:, jlist])
        return round(float(err.mean()), 4), round(float(err.max()), 4)

    all_sl = np.ones(T, dtype=bool)
    rot_all = rot_err_deg(all_sl)
    rot_chain = rot_err_deg(all_sl, chain_idxs)
    rot_kf = rot_err_deg(kf_mask, chain_idxs)
    rot_nkf = rot_err_deg(nkf_mask, chain_idxs)

    # Inactive motion: root-relative RMS deviation of non-chain joints from reference (or from frame 0 if idle)
    inactive_vs_ref = rms_err(fk_rel, ref_rel, all_sl, non_chain)
    # Idle drift: frame-to-frame max/RMS deviation from frame 0 across all joints (root-rel)
    idle_drift = rms_err(fk_rel, np.repeat(fk_rel[:1], T, axis=0), all_sl) if is_idle else None
    # Root drift (world XZ + Y)
    root_drift = round(float(np.sqrt(np.mean(np.sum((fk_pos[:, root_idx] - ref_pos[:T, root_idx]) ** 2, axis=-1)))), 6)
    # Jerk P95 (3rd difference at 30 FPS -> BU/s^3)
    if T >= 4:
        jerk = np.diff(fk_rel, n=3, axis=0) * (30.0 ** 3)
        jerk_norm = np.linalg.norm(jerk, axis=-1)
        jerk_p95 = round(float(np.percentile(jerk_norm, 95)), 2)
    else:
        jerk_p95 = 0.0
    bone_err = round(float(np.max(np.abs(np.linalg.norm(fk_pos[:, 1:] - fk_pos[:, parents[1:]], axis=-1) - bone_lens))), 6)

    # Position RMS on RIC channel (ee and chain)
    ric_pos_rms_ee = rms_err(ric_pos, ref_pos[:T], all_sl, ee_idxs)
    ric_pos_rms_all = rms_err(ric_pos, ref_pos[:T], all_sl)
    ric_fk_gap_all = rms_err(ric_pos, fk_pos, all_sl)
    ric_fk_gap_ee = rms_err(ric_pos, fk_pos, all_sl, ee_idxs)

    # Root-rel FK RMS (matches historical Box2UniMate_A report metric on ee!)
    fk_ee_rel_rms = rms_err(fk_rel, ref_rel, all_sl, ee_idxs)
    fk_chain_rel_rms = rms_err(fk_rel, ref_rel, all_sl, chain_idxs)
    fk_all_rel_rms = rms_err(fk_rel, ref_rel, all_sl)
    fk_all_world_rms = rms_err(fk_pos, ref_pos[:T], all_sl)

    # Keyframe vs Non-keyframe splits
    kf_fk_all = rms_err(fk_rel, ref_rel, kf_mask)
    nkf_fk_all = rms_err(fk_rel, ref_rel, nkf_mask)
    kf_fk_ee = rms_err(fk_rel, ref_rel, kf_mask, ee_idxs)
    nkf_fk_ee = rms_err(fk_rel, ref_rel, nkf_mask, ee_idxs)

    return {
        "ric_pos_rms_ee_bu": ric_pos_rms_ee,
        "ric_pos_rms_all_bu": ric_pos_rms_all,
        "fk_ee_rel_rms_bu": fk_ee_rel_rms,
        "fk_chain_rel_rms_bu": fk_chain_rel_rms,
        "fk_all_rel_rms_bu": fk_all_rel_rms,
        "fk_all_world_rms_bu": fk_all_world_rms,
        "ric_fk_gap_all_bu": ric_fk_gap_all,
        "ric_fk_gap_ee_bu": ric_fk_gap_ee,
        "rot_all_mean_deg": rot_all[0] if rot_all else None,
        "rot_all_max_deg": rot_all[1] if rot_all else None,
        "rot_chain_mean_deg": rot_chain[0] if rot_chain else None,
        "rot_chain_max_deg": rot_chain[1] if rot_chain else None,
        "kf_fk_all_rel_bu": kf_fk_all,
        "nkf_fk_all_rel_bu": nkf_fk_all,
        "kf_fk_ee_rel_bu": kf_fk_ee,
        "nkf_fk_ee_rel_bu": nkf_fk_ee,
        "kf_rot_chain_mean_deg": rot_kf[0] if rot_kf else None,
        "nkf_rot_chain_mean_deg": rot_nkf[0] if rot_nkf else None,
        "inactive_motion_bu": inactive_vs_ref,
        "idle_drift_bu": idle_drift,
        "root_drift_bu": root_drift,
        "jerk_p95": jerk_p95,
        "bone_len_max_err_bu": bone_err,
    }, fk_pos, ric_pos, rec_lrot


def load_clips(names, dataset_filter="all"):
    clips = []
    if dataset_filter in ("all", "synthetic"):
        syn_m = json.loads((EXP / "inputs/synthetic/manifest.json").read_text(encoding="utf-8"))
        for sid, info in syn_m.items():
            z = np.load(EXP / "features/encoded" / f"{sid}.npz")
            limb = info["limb"]
            chain = [names.index(f"mixamorig:{n}") for n in CHAIN_BY_LIMB[limb]]
            ee = [names.index(f"mixamorig:{n}") for n in EE_BY_LIMB[limb]]
            anchors = [0, 8, 16, 24, 32, 40, 48, 56, 59]
            clips.append({
                "id": sid,
                "dataset": "synthetic_gt",
                "prompt": info["prompt"],
                "limb": limb,
                "is_idle": "idle" in sid,
                "chain_idxs": chain,
                "ee_idxs": ee,
                "dense_frames": list(range(60)),
                "sparse_frames": anchors,
                "features": z["features"].astype(np.float64),
                "normalized": z["normalized"].astype(np.float32),
                "mean": z["mean"].astype(np.float64),
                "std": z["std"].astype(np.float64),
                "ref_pos": z["gt_global_positions"].astype(np.float64),
                "ref_lrot": z["gt_local_rotations"].astype(np.float64),
            })

    if dataset_filter in ("all", "real"):
        real_m = json.loads((EXP / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))
        for vn, info in real_m.items():
            z = np.load(info["unimate_features_npz"])
            m5 = np.load(info["M5_win60_motion_npz"])
            lo, hi = info["unimate_window"]
            valid = z["valid_30"].astype(bool)[lo:hi]
            dense_f = [t for t in range(60) if t < len(valid) and valid[t]]
            sparse_f = [t for t in info["win_anchors_rel"] if t in dense_f]
            if not sparse_f and dense_f:
                sparse_f = [dense_f[0], dense_f[-1]]
            limb = info["primary_limb"]
            chain = [names.index(f"mixamorig:{n}") for n in CHAIN_BY_LIMB[limb]]
            ee = [int(x) for x in info["active_end_effectors"]]
            clips.append({
                "id": vn,
                "dataset": "real_mocap_m5ref",
                "prompt": info["prompt"],
                "limb": limb,
                "is_idle": "idle" in vn,
                "chain_idxs": chain,
                "ee_idxs": ee,
                "dense_frames": dense_f,
                "sparse_frames": sparse_f,
                "features": z["features"][lo:lo + 60].astype(np.float64),
                "normalized": z["normalized"][lo:lo + 60].astype(np.float32),
                "mean": z["mean"].astype(np.float64),
                "std": z["std"].astype(np.float64),
                "ref_pos": m5["global_positions"][:60].astype(np.float64),
                "ref_lrot": m5["local_rotations"][:60].astype(np.float64),
            })
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=None, help="Subset of clip IDs (for smoke test)")
    ap.add_argument("--dataset", choices=["all", "synthetic", "real"], default="all")
    ap.add_argument("--densities", nargs="*", default=["dense", "sparse"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43])
    ap.add_argument("--save_raw", action="store_true", help="Save raw g and keep_mask for every ablation")
    ap.add_argument("--verify_official", action="store_true", help="Verify batch ODE replica matches official generate_samples on 1 item")
    ap.add_argument("--out_json", type=str, default="metrics/ablations_all.json")
    args = ap.parse_args()

    os.chdir(UNI)
    sys.path.insert(0, str(UNI))
    import torch
    from accelerate.utils import set_seed
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.inference.generate import ClassifierFreeSampleModel, generate_samples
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
    assert h.hexdigest() == CKPT_SHA

    c = MainConfig.from_json(EXP_CKPT_DIR / "config.json")
    rig = np.load(RIG_COND, allow_pickle=True).item()[RIG_NAME]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    root_idx = names.index("mixamorig:Hips")
    bone_lens = np.linalg.norm(offsets[1:], axis=-1)[None, :]

    clips = load_clips(names, args.dataset)
    if args.clips:
        wanted = set(args.clips)
        clips = [cl for cl in clips if cl["id"] in wanted]
    assert clips, "No clips matched!"
    print(f"[Ablations] Selected {len(clips)} clips x {len(args.densities)} densities x {len(args.seeds)} seeds x {len(ABLATIONS)} ablations = {len(clips)*len(args.densities)*len(args.seeds)*len(ABLATIONS)} runs", flush=True)

    dev = torch.device("cuda:0")
    ds = create_skeleton_dataset(c.dataset, c.model, str(EXP_CKPT_DIR / "dataset_stats.npy"))
    assert ds.motion_dataset.add_cond_object(RIG_NAME, rig, "mixamo") == "mixamo"

    enc = _make_text_encoder(c, dev)
    caps = {cl["id"]: _encode_prompt(enc, cl["prompt"]) for cl in clips}
    del enc
    _release_gpu()
    print(f"[Ablations] Encoded {len(caps)} prompts, freed T5.", flush=True)

    # Pre-build B=6 cond dict per clip (shared across A0-A5)
    B = len(ABLATIONS)
    conds_b, conds_1, refs_1 = {}, {}, {}
    for cl in clips:
        ref1, c1 = create_sample_condition(c, ds, test_case_captions=[(RIG_NAME, cl["prompt"], caps[cl["id"]])])
        refs_1[cl["id"]] = tuple(ref1.shape)
        conds_1[cl["id"]] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in c1.items()}
        _, cb = create_sample_condition(c, ds, test_case_captions=[(RIG_NAME, cl["prompt"], caps[cl["id"]])] * B)
        conds_b[cl["id"]] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in cb.items()}

    dif, sampler = _build_diffusion(c)
    model = create_model(c.dataset, c.model)
    _load_checkpoint(model, str(ck), c)
    model.to(dev).eval()
    sample_model = ClassifierFreeSampleModel(model, cfg_scale=3)
    print(f"[Ablations] Loaded model onto {torch.cuda.get_device_name(0)}", flush=True)

    # Optional bit-exact verification vs official generate_samples
    if args.verify_official:
        cl0 = clips[0]
        sh1 = refs_1[cl0["id"]]
        x1 = np.zeros(sh1, dtype=np.float32)
        x1[0, :52, :, :60] = cl0["normalized"].transpose(1, 2, 0)
        m1 = build_ablation_mask("A3", sh1[1:], names, parents, root_idx, cl0["chain_idxs"], cl0["ee_idxs"], cl0["dense_frames"])[None]
        set_seed(42)
        with torch.inference_mode():
            g_off = generate_samples(
                model, conds_1[cl0["id"]], sh1, c.training.diff_model, dif,
                gen_diffusion=sampler, device=dev, cfg_scale=3,
                x1_known=torch.from_numpy(x1).to(dev),
                keep_mask=torch.from_numpy(m1).to(dev),
            ).cpu().numpy()
        set_seed(42)
        eps1 = torch.randn(sh1, device=dev)
        with torch.inference_mode():
            g_rep = ode_sample_with_eps(
                sample_model, sampler.transport, conds_1[cl0["id"]],
                torch.from_numpy(x1).to(dev), torch.from_numpy(m1).to(dev),
                eps1, num_steps=50, device=dev,
            ).cpu().numpy()
        diff_eq = float(np.max(np.abs(g_off - g_rep)))
        print(f"[Verify] Replica vs official generate_samples max|diff| = {diff_eq:.3e}", flush=True)
        assert diff_eq < 1e-6, f"Replica mismatch: {diff_eq}"

    out_path = EXP / args.out_json
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t_start = time.monotonic()

    # Save exact mask specs once for auditability
    mask_specs = {}

    for ci, cl in enumerate(clips, 1):
        cid = cl["id"]
        sh1 = refs_1[cid]
        _, J_pad, D, T_pad = sh1
        x_single = np.zeros((J_pad, D, T_pad), dtype=np.float32)
        x_single[:52, :, :60] = cl["normalized"].transpose(1, 2, 0)
        x_batch = np.repeat(x_single[None], B, axis=0)
        x_t = torch.from_numpy(x_batch).to(dev)
        cond_b = conds_b[cid]

        results.setdefault(cid, {"dataset": cl["dataset"], "limb": cl["limb"], "is_idle": cl["is_idle"], "runs": {}})
        mask_specs[cid] = {
            "chain": [names[j] for j in cl["chain_idxs"]],
            "chain_rot_slots": [names[j] for j in child_slots_of(cl["chain_idxs"], parents)],
            "hips_rot_slots": [names[j] for j in child_slots_of([root_idx], parents)],
            "end_effectors": [names[j] for j in cl["ee_idxs"]],
            "sparse_frames": cl["sparse_frames"],
        }

        for density in args.densities:
            frames = cl["dense_frames"] if density == "dense" else cl["sparse_frames"]
            masks_np = np.stack([
                build_ablation_mask(ab, (J_pad, D, T_pad), names, parents, root_idx, cl["chain_idxs"], cl["ee_idxs"], frames)
                for ab in ABLATIONS
            ], axis=0)
            m_t = torch.from_numpy(masks_np).to(dev)

            for seed in args.seeds:
                torch.cuda.reset_peak_memory_stats()
                t0 = time.monotonic()
                set_seed(seed)
                eps_1 = torch.randn((1, J_pad, D, T_pad), device=dev)
                eps_b = eps_1.expand(B, -1, -1, -1).contiguous()
                with torch.inference_mode():
                    g_b = ode_sample_with_eps(
                        sample_model, sampler.transport, cond_b, x_t, m_t, eps_b, num_steps=50, device=dev
                    ).cpu().numpy()
                elapsed = time.monotonic() - t0
                peak_mib = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                assert np.isfinite(g_b).all()

                line = []
                for bi, ab in enumerate(ABLATIONS):
                    g_i = g_b[bi]
                    m_i = masks_np[bi]
                    kept_err = float(np.max(np.abs(g_i[m_i] - x_single[m_i])))
                    assert kept_err < 1e-4, f"kept_err={kept_err} on {cid} {ab} {density} s{seed}"
                    feat_out = g_i[:52, :, :60].transpose(2, 0, 1).astype(np.float64) * cl["std"] + cl["mean"]
                    metrics, fk_pos, ric_pos, rec_lrot = compute_metrics(
                        feat_out, cl["ref_pos"], cl["ref_lrot"], cl["features"],
                        parents, offsets, bone_lens, root_idx, cl["chain_idxs"], cl["ee_idxs"],
                        frames, cl["is_idle"],
                        recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot,
                        recover_unimate_anim_from_rot, positions_global,
                    )
                    metrics.update({
                        "kept_norm_max_err": round(kept_err, 8),
                        "batch_elapsed_s": round(elapsed, 2),
                        "per_sample_equiv_s": round(elapsed / B, 2),
                        "peak_batch_alloc_mib": peak_mib,
                        "n_constrained_frames": len(frames),
                        "n_masked_elements": int(m_i[:52, :, :60].sum()),
                    })
                    key = f"{ab}_{density}_s{seed}"
                    results[cid]["runs"][key] = metrics

                    run_dir = EXP / "runs/ablations" / cid / f"{ab}_{density}_s{seed}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    save_kw = dict(
                        global_positions=fk_pos.astype(np.float32),
                        ric_positions=ric_pos.astype(np.float32),
                        local_rotations=rec_lrot.astype(np.float32),
                        features_denorm=feat_out.astype(np.float32),
                        joint_names=np.asarray(names),
                        parents=parents,
                        tpos_offsets=offsets,
                        fps=30,
                        kf_frames=np.asarray(frames, dtype=np.int32),
                    )
                    if args.save_raw:
                        save_kw["raw_g"] = g_i[:52, :, :60].astype(np.float32)
                        save_kw["keep_mask"] = m_i[:52, :, :60]
                    np.savez_compressed(run_dir / "outputs.npz", **save_kw)
                    line.append(f"{ab}:fk={metrics['fk_all_rel_rms_bu']:.3f}/ee={metrics['fk_ee_rel_rms_bu']:.3f}/g={metrics['ric_fk_gap_all_bu']:.3f}")

                print(f"[{ci:02d}/{len(clips)}] {cid:28s} {density:6s} s{seed} ({elapsed:.1f}s, {peak_mib:.0f}MiB) | " + " ".join(line), flush=True)

        # Save incrementally after each clip so nothing is ever lost
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    (EXP / "features/masks/ablation_mask_specs.json").write_text(json.dumps(mask_specs, indent=2), encoding="utf-8")
    print(f"\n=== ABLATIONS COMPLETE in {time.monotonic()-t_start:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
