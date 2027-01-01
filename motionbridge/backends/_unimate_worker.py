"""Isolated GPU worker for UniMateAdapter (runs inside the verified `unimate` Conda environment)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from motionbridge.backends.unimate import build_unimate_hml_mask
from motionbridge.io.bundle import (
    load_condition_bundle,
    load_initial_pose_bundle,
    save_result_bundle,
)
from motionbridge.kinematics.fk import check_bone_lengths, forward_kinematics
from motionbridge.kinematics.interpolation import kinematic_refine_r5
from motionbridge.schema.result import MotionResult


def _to_local_path(p: str) -> Path:
    if len(p) >= 2 and p[1] == ":" and os.name != "nt":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return Path(f"/mnt/{drive}{rest}")
    return Path(p)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _reflow_sample_ode(sample_model, transport, cond, x1_known, keep_mask, x_init, eps, t_start, base_steps, device):
    import torch

    t0, t1 = transport.check_interval(
        transport.train_eps,
        transport.sample_eps,
        sde=False,
        eval=True,
        reverse=False,
        last_step_size=0.0,
    )
    ts_lo = max(float(t0), float(t_start))
    n_steps = max(4, int(round(base_steps * (t1 - ts_lo) / max(t1 - t0, 1e-6)))) if t_start > 0.0 else base_steps

    x = (1.0 - ts_lo) * eps + ts_lo * x_init

    def _replace(x_t, t_scalar):
        t_blend = (1.0 - t_scalar) * eps + t_scalar * x1_known
        return torch.where(keep_mask, t_blend, x_t)

    x = _replace(x, ts_lo)
    ts = torch.linspace(ts_lo, t1, n_steps + 1, device=device)
    for i in range(n_steps):
        t_cur = ts[i]
        t_next = ts[i + 1]
        dt = t_next - t_cur
        t_batch = torch.full((x.size(0),), t_cur.item(), device=device, dtype=x.dtype)
        v = sample_model(x, t_batch, cond=cond)
        x = x + dt * v
        x = _replace(x, t_next)
    return x, int(n_steps), float(ts_lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--initial_pose", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cond = load_condition_bundle(args.condition)
    init = load_initial_pose_bundle(args.initial_pose)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    uni_repo = _to_local_path(cfg["unimate_repo"])
    ckpt_dir = _to_local_path(cfg["checkpoint_dir"])
    rig_cond_path = _to_local_path(cfg["rig_cond_npy"])
    rig_key = str(cfg.get("rig_key", "XBot52"))

    os.chdir(uni_repo)
    if str(uni_repo) not in sys.path:
        sys.path.insert(0, str(uni_repo))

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
        _build_diffusion,
        _encode_prompt,
        _load_checkpoint,
        _make_text_encoder,
        _release_gpu,
    )
    from unimate.models.factory import create_model
    from unimate.utils.motion_utils import (
        compute_rots_from_tpos,
        compute_unimate_motion_feats,
        recover_unimate_anim_from_rot,
    )

    t0 = time.perf_counter()
    skel = cond.skeleton
    J = skel.num_joints
    parents = skel.parents.astype(np.int32)
    offsets = skel.rest_offsets.astype(np.float64)

    audit = build_unimate_hml_mask(
        cond,
        tail_frame_policy=str(cfg.get("tail_frame_policy", "duplicate_last")),
        lock_vel_on_contiguous=bool(cfg.get("lock_vel_on_contiguous", False)),
    )
    n_feat_valid = int(audit["n_feat_valid"])
    mask_np = audit["hml_mask"]  # (1, 71, 12, 60)

    c = MainConfig.from_json(ckpt_dir / "config.json")
    ck = ckpt_dir / "checkpoints" / "checkpoint_step_150000.pt"
    ckpt_sha = _sha256_file(ck)
    rig_dict = np.load(rig_cond_path, allow_pickle=True).item()[rig_key]

    face_ids = skel.metadata.get("face_joint_ids") or []
    if len(face_ids) == 2 and all(skel.has_joint(fid) for fid in face_ids):
        face_idx = [skel.joint_index(face_ids[0]), skel.joint_index(face_ids[1])]
    else:
        face_idx = [int(i) for i in np.asarray(rig_dict["face_joint_idxs"]).tolist()]

    stats = np.load(ckpt_dir / "dataset_stats.npy", allow_pickle=True).item()["mixamo"]
    mean = np.tile(stats["mean_local"], (J, 1)).astype(np.float64)
    mean[skel.root_idx] = stats["mean_root"]
    std = np.tile(stats["std_local"], (J, 1)).astype(np.float64)
    std[skel.root_idx] = stats["std_root"]

    def _encode_sequence(lrot_seq: np.ndarray, rpos_seq: np.ndarray) -> np.ndarray:
        if audit["tail_frame_policy"] == "duplicate_last" and len(lrot_seq) == n_feat_valid:
            lrot_pad = np.concatenate([lrot_seq, lrot_seq[-1:]], axis=0)
            rpos_pad = np.concatenate([rpos_seq, rpos_seq[-1:]], axis=0)
        else:
            lrot_pad = lrot_seq[: n_feat_valid + 1]
            rpos_pad = rpos_seq[: n_feat_valid + 1]
        gpos, _ = forward_kinematics(lrot_pad, rpos_pad, skel)
        coord = np.repeat(offsets[None], len(lrot_pad), axis=0)
        coord[:, skel.root_idx] = rpos_pad
        anim = Animation(
            rotations=Quaternions(lrot_pad),
            positions=coord,
            offsets=offsets,
            parents=parents,
            orients=Quaternions.id(0),
        )
        facing = get_root_facing_quat(gpos, face_idx, body_axis=False)
        tpos_id = Quaternions(np.broadcast_to([1.0, 0.0, 0.0, 0.0], lrot_pad.shape).copy())
        rebased = compute_rots_from_tpos(tpos_id, anim.rotations, parents)
        feats = np.asarray(compute_unimate_motion_feats(gpos, rebased, parents, facing), dtype=np.float64)
        return apply_normalization(feats, mean, std).astype(np.float32)

    # Zero-leakage encoding strictly from initial pose (built only from allowed observations!)
    norm_init = _encode_sequence(init.local_rotations, init.root_positions)  # (n_feat_valid, J, 12)
    # Build x1_known: where condition is masked, initial_pose equals condition verbatim (verified by zero-leakage)
    sh = tuple(audit["feature_shape"])
    x_init_np = np.zeros(sh, dtype=np.float32)
    x_init_np[0, :J, :, :n_feat_valid] = norm_init.transpose(1, 2, 0)
    if n_feat_valid < sh[3]:
        x_init_np[0, :J, :, n_feat_valid:] = x_init_np[0, :J, :, n_feat_valid - 1 : n_feat_valid]
    x1_np = x_init_np.copy()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ds = create_skeleton_dataset(c.dataset, c.model, str(ckpt_dir / "dataset_stats.npy"))
    ds.motion_dataset.add_cond_object(rig_key, rig_dict, "mixamo")

    prompt_text = str(cfg.get("prompt_text", ""))
    enc = _make_text_encoder(c, dev)
    cap_emb = _encode_prompt(enc, prompt_text)
    del enc
    _release_gpu()

    _, model_cond = create_sample_condition(c, ds, test_case_captions=[(rig_key, prompt_text, cap_emb)])
    model_cond = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in model_cond.items()}

    _, sampler = _build_diffusion(c)
    model = create_model(c.dataset, c.model)
    _load_checkpoint(model, str(ck), c)
    model.to(dev).eval()
    sample_model = ClassifierFreeSampleModel(model, cfg_scale=float(cfg.get("cfg_scale", 3.0)))

    seed = int(cfg.get("seed", 42))
    t_start = float(cfg.get("t_start", 0.75))
    steps = int(cfg.get("steps", 50))
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    eps = torch.randn(sh, device=dev)
    with torch.inference_mode():
        g_t, actual_steps, ts_lo = _reflow_sample_ode(
            sample_model,
            sampler.transport,
            model_cond,
            torch.from_numpy(x1_np).to(dev),
            torch.from_numpy(mask_np).to(dev),
            torch.from_numpy(x_init_np).to(dev),
            eps,
            t_start=t_start,
            base_steps=steps,
            device=dev,
        )
        g = g_t.cpu().numpy()

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    assert np.isfinite(g).all(), "UniMate output contains non-finite values"
    kept_err = float(np.max(np.abs((g - x1_np)[mask_np]))) if np.any(mask_np) else 0.0
    assert kept_err < 1e-4, f"UniMate kept_err too large: {kept_err}"

    feat_out = g[0, :J, :, :n_feat_valid].transpose(2, 0, 1).astype(np.float64) * std + mean
    anim_out = recover_unimate_anim_from_rot(feat_out, parents, offsets)
    raw_pos = np.asarray(positions_global(anim_out), dtype=np.float64)
    raw_lrot = np.asarray(anim_out.rotations.qs, dtype=np.float64)
    raw_root = raw_pos[:, skel.root_idx].copy()

    # Handle exact_61 output length alignment explicitly if T == 61
    T_out = cond.num_frames
    warnings: list[str] = []
    if len(raw_pos) < T_out:
        raw_pos = np.concatenate([raw_pos, raw_pos[-1:]], axis=0)[:T_out]
        raw_lrot = np.concatenate([raw_lrot, raw_lrot[-1:]], axis=0)[:T_out]
        raw_root = np.concatenate([raw_root, raw_root[-1:]], axis=0)[:T_out]
        warnings.append(f"UniMate decoded {n_feat_valid} poses for {T_out}-frame condition; duplicated tail pose explicitly.")

    final_pos, final_lrot, final_root = raw_pos, raw_lrot, raw_root
    if bool(cfg.get("apply_r5", False)):
        final_pos, final_lrot, final_root = kinematic_refine_r5(
            raw_lrot,
            raw_root,
            init.local_rotations,
            init.root_positions,
            init.observed_joint_mask,
            init.observed_root_mask,
            skel,
        )

    bl_audit = check_bone_lengths(final_pos, skel)
    elapsed = time.perf_counter() - t0
    res = MotionResult(
        timestamps=cond.timestamps.copy(),
        fps=cond.fps,
        source_frame_ids=cond.source_frame_ids.copy(),
        skeleton=skel,
        local_rotations=final_lrot,
        root_positions=final_root,
        global_positions_fk=final_pos,
        global_positions_direct=None,
        backend_name="unimate",
        condition_ref=dict(init.condition_ref),
        initial_pose_ref={"method": init.method, "metadata": dict(init.metadata)},
        backend_mask_stats={
            "feature_shape": list(sh),
            "n_feat_valid": n_feat_valid,
            "locked_cell_count": audit["locked_cell_count"],
            "locked_fraction": audit["locked_fraction"],
            "rot_slot_locked_fraction": audit["rot_slot_locked_fraction"],
            "vel_channel_locked_count": audit["vel_channel_locked_count"],
            "kept_norm_max_err": round(kept_err, 8),
        },
        action_description=prompt_text if cfg.get("use_text_prompt") else None,
        seed=seed,
        backend_config={
            "checkpoint": str(ck.name),
            "checkpoint_sha256": ckpt_sha,
            "t_start_requested": t_start,
            "t_start_actual": ts_lo,
            "steps_base": steps,
            "steps_executed": actual_steps,
            "cfg_scale": float(cfg.get("cfg_scale", 3.0)),
            "apply_r5": bool(cfg.get("apply_r5", False)),
            "use_text_prompt": bool(cfg.get("use_text_prompt", False)),
            "tail_frame_policy": audit["tail_frame_policy"],
            "device": str(dev),
            "peak_vram_mb": round(peak_vram_mb, 2),
        },
        elapsed_s=round(elapsed, 4),
        warnings=warnings,
        limitations=[
            "HML-12 encodes parent rotations in child slots and ignores non-root 0:3 positions during FK decoding.",
            "v0.1 validates single 60-feature window only (long-sequence stitching is not claimed).",
        ],
        metadata={"bone_length_audit": bl_audit},
    )
    save_result_bundle(res, args.out)


if __name__ == "__main__":
    main()
