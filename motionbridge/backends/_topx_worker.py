"""Isolated GPU worker for TopXAdapter (runs inside the verified `topx` Conda environment)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from motionbridge.backends.topx import TOPX_SEMANTIC_DIM, build_topx_ktjd_mask
from motionbridge.geometry.rotations import mat_to_quat, quat_to_mat
from motionbridge.io.bundle import (
    load_condition_bundle,
    load_initial_pose_bundle,
    save_result_bundle,
)
from motionbridge.kinematics.fk import check_bone_lengths, local_to_world_rest_delta, world_rest_delta_to_local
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


def _load_topx_rig_dict(rig_cache_npz: Path) -> dict:
    with np.load(rig_cache_npz, allow_pickle=False) as z:
        return {
            "joint_names": [str(x) for x in z["joint_names"]],
            "parents": z["parents"].astype(np.int32),
            "P_rest_global": z["P_rest_global"].astype(np.float64),
            "R_rest_global": z["R_rest_global"].astype(np.float64),
            "R_rest_local": z["R_rest_local"].astype(np.float64),
            "offset_parent_local": z["offset_parent_local"].astype(np.float64),
            "rotation_source_kind": z["rotation_source_kind"],
            "serve_kinds": z["rotation_source_kind"],
            "s_rig": float(z["s_rig"]),
            "source": str(rig_cache_npz.name),
            "joint_descriptions": [str(x) for x in z["joint_descriptions"]],
            "u_forward_local": (z["R_rest_global"][0].T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)),
        }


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

    topx_repo = _to_local_path(cfg["topx_repo"])
    ckpt_path = _to_local_path(cfg["checkpoint_path"])
    rig_cache_npz = _to_local_path(cfg["rig_cache_npz"])
    joint_sem_path = _to_local_path(cfg["joint_sem_npy"])
    text_emb_path = _to_local_path(cfg["text_emb_npy"]) if cfg.get("text_emb_npy") else None
    zero_text_path = _to_local_path(cfg["zero_text_emb_npy"]) if cfg.get("zero_text_emb_npy") else None

    if str(topx_repo) not in sys.path:
        sys.path.insert(0, str(topx_repo))

    import torch
    from scripts.generate import build_item, load_model, rig_stats
    from src.data.constants import _STD_FLOOR
    from src.data.ktjd17.codec import SmootherConfig, encode_ktjd17_channels
    from src.data.ktjd17.decoder import decode_ktjd17
    from src.data.rig_features import collate

    t0 = time.perf_counter()
    skel = cond.skeleton
    T, J = cond.num_frames, cond.num_joints
    root_idx = skel.root_idx
    rig = _load_topx_rig_dict(rig_cache_npz)
    if rig["joint_names"] != skel.joint_ids:
        raise ValueError("TopX rig_cache_npz joint ordering does not match condition.skeleton.joint_ids")
    if not np.array_equal(rig["parents"], skel.parents) or not np.allclose(
        rig["P_rest_global"], skel.rest_global_positions, atol=1e-6
    ):
        raise ValueError("TopX cache parents or rest positions do not match target")

    joint_sem = np.load(joint_sem_path, allow_pickle=False).astype(np.float32)
    use_text = bool(cfg.get("use_text_prompt", False))
    if use_text and text_emb_path is not None and text_emb_path.is_file():
        text_emb = np.load(text_emb_path, allow_pickle=False).astype(np.float32)
        text_source = str(text_emb_path.name)
    elif zero_text_path is not None and zero_text_path.is_file():
        text_emb = np.load(zero_text_path, allow_pickle=False).astype(np.float32)
        text_source = f"zero:{zero_text_path.name}"
    else:
        text_emb = np.zeros((TOPX_SEMANTIC_DIM,), dtype=np.float32)
        text_source = "zero_fallback"

    audit = build_topx_ktjd_mask(
        cond,
        lock_vel_on_contiguous=bool(cfg.get("lock_vel_on_contiguous", False)),
    )
    cond_mask = audit["ktjd_mask"]  # [T, J, 17]

    # Convert MotionInitialPose local rotations -> TopX continuation-frame local SO(3)
    W_global = local_to_world_rest_delta(init.local_rotations, skel)
    R_topx_global = np.matmul(W_global, rig["R_rest_global"][None])
    R_topx_local = np.empty_like(R_topx_global)
    for j in skel.topological_order():
        p = int(skel.parents[j])
        if p < 0:
            R_topx_local[:, j] = R_topx_global[:, j]
        else:
            R_topx_local[:, j] = np.matmul(np.swapaxes(R_topx_global[:, p], -1, -2), R_topx_global[:, j])

    mu, sd, cv = rig_stats(rig)
    u_fwd = np.asarray(rig["u_forward_local"], dtype=np.float64)
    u_fwd = u_fwd / np.linalg.norm(u_fwd)
    enc = encode_ktjd17_channels(
        parents=rig["parents"],
        root_positions=init.root_positions.astype(np.float64),
        local_rotations=R_topx_local,
        offset_parent_local=rig["offset_parent_local"],
        R_rest_global=rig["R_rest_global"],
        s_rig=rig["s_rig"],
        fps_target=float(cond.fps),
        smoother=SmootherConfig(),
        contact_tau_h=0.02,
        contact_tau_v=0.05,
        heading_carrier_joint=root_idx,
        u_forward_local=u_fwd,
        heading_eps_h=1e-3,
    )
    init_norm = ((enc.motion.astype(np.float32) - mu[None]) / (sd[None] + _STD_FLOOR)).astype(np.float32)
    cond_norm = init_norm.copy()

    # Overwrite position channels (0:3) directly from masked condition.positions (relative to zero-leakage smooth_xz!)
    ox, oz = float(enc.origin_xz[0]), float(enc.origin_xz[1])
    gy = float(enc.ground_shift_y)
    smooth_xz = enc.motion[:, root_idx, 13:15] + np.array([ox, oz])[None]
    for t in range(T):
        for j in range(J):
            if cond.pos_mask[t, j] and np.all(np.isfinite(cond.positions[t, j])):
                qp = np.array(
                    [
                        cond.positions[t, j, 0] - smooth_xz[t, 0],
                        cond.positions[t, j, 1] + gy,
                        cond.positions[t, j, 2] - smooth_xz[t, 1],
                    ],
                    dtype=np.float64,
                )
                cond_norm[t, j, 0:3] = (qp.astype(np.float32) - mu[j, 0:3]) / (sd[j, 0:3] + _STD_FLOOR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    ckpt_sha = _sha256_file(ckpt_path)
    model, ca, _ = load_model(str(ckpt_path), device)

    item, _ = build_item(rig, ca, text_emb, joint_sem, T)
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate([item]).items()}
    x_ref = b["x"][..., :17].contiguous()
    is_target = b["is_target"]

    cm_full = torch.zeros_like(x_ref, dtype=torch.bool)
    cn_t = torch.from_numpy(cond_norm).to(device)
    cm_t = torch.from_numpy(cond_mask).to(device)
    x_ref[0, 1 : 1 + T, :J] = torch.where(cm_t, cn_t, x_ref[0, 1 : 1 + T, :J])
    cm_full[0, 1 : 1 + T, :J] = cm_t

    cvt = torch.zeros(1, x_ref.shape[2], 17, dtype=torch.bool, device=device)
    cvt[0, :J] = torch.from_numpy(cv).to(device)
    cv_b = cvt[:, None].to(x_ref.dtype)
    x_ref = x_ref * cv_b

    hv = (b["x"][:, :, root_idx, 17] > 0.5).to(x_ref.dtype).clone()
    hv[is_target] = 1.0
    x_ref[:, :, root_idx, 15:17] *= hv[:, :, None]

    seed = int(cfg.get("seed", 42))
    steps = int(cfg.get("steps", 50))
    t_start_req = float(cfg.get("t_start", 0.75))
    cfg_text = float(cfg.get("cfg_text", 2.0))
    i_start = max(0, min(steps - 1, int(round(t_start_req * steps))))
    t_s = float(i_start / steps)

    torch.manual_seed(seed)
    noise = torch.randn_like(x_ref) * cv_b
    if i_start > 0:
        x_init_t = x_ref.clone()
        x_init_t[0, 1 : 1 + T, :J] = torch.from_numpy(init_norm).to(device)
        x_init_t = x_init_t * cv_b
        x_start = (1.0 - t_s) * noise + t_s * x_init_t
    else:
        x_start = noise

    x = torch.where(is_target[..., None, None], x_start, x_ref)
    x = torch.where(cm_full, x_ref, x)

    g2kw = {k: b[k] for k in ("struct_feats", "updown", "spectral_feats") if k in b}
    model_cond = {
        "joint_bias": b["joint_bias"],
        "frame_valid": b["frame_valid"],
        "joint_valid": b["joint_valid"],
        "text": b["text"],
        "joint_sem": b["joint_sem"],
        **g2kw,
    }
    guided = cfg_text != 1.0
    if guided:
        cond_u = {**model_cond, "text": torch.zeros_like(model_cond["text"])}

    with torch.no_grad():
        for i in range(i_start, steps):
            t = torch.full((x.shape[0],), i / steps, device=device)
            if not guided:
                x1_pred = model(x, t, is_target=is_target, **model_cond)
            else:
                x_t = model(x, t, is_target=is_target, **model_cond)
                x_u = model(x, t, is_target=is_target, **cond_u)
                x1_pred = x_u + cfg_text * (x_t - x_u)
            step = (x1_pred - x) / (steps - i)
            x = torch.where(is_target[..., None, None], x + step, x_ref)
            x = torch.where(cm_full, x_ref, x)
            x = x * cv_b

    seg = x[0].float().cpu().numpy()[1 : 1 + T, :J]
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    assert np.isfinite(seg).all(), "TopX output contains non-finite values"
    # Verify exact clamping on valid masked cells
    cv_mask = cond_mask & cv[None, :J, :]
    kept_err = float(np.max(np.abs((seg - cond_norm)[cv_mask]))) if np.any(cv_mask) else 0.0
    assert kept_err < 1e-4, f"TopX kept_err too large: {kept_err}"

    raw_out = seg.astype(np.float64) * (sd[:J][None].astype(np.float64) + _STD_FLOOR) + mu[:J][None].astype(np.float64)
    dec = decode_ktjd17(
        raw_out,
        parents=rig["parents"],
        R_rest_global=rig["R_rest_global"],
        R_rest_local=rig["R_rest_local"],
        offset_parent_local=rig["offset_parent_local"],
        rotation_source_kind=rig["rotation_source_kind"],
        strict_gt=False,
    )
    W_out = np.matmul(dec.global_rotations, np.swapaxes(rig["R_rest_global"], -1, -2)[None])
    pos_direct = dec.positions_direct.copy()
    pos_fk = dec.positions_fk.copy()
    pos_direct[..., 0] += ox
    pos_direct[..., 2] += oz
    pos_fk[..., 0] += ox
    pos_fk[..., 2] += oz
    pos_direct[..., 1] -= gy
    pos_fk[..., 1] -= gy

    raw_lrot = world_rest_delta_to_local(W_out, skel)
    raw_root = pos_fk[:, root_idx].copy()

    final_pos, final_lrot, final_root = pos_fk, raw_lrot, raw_root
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
    direct_fk_rms = float(np.sqrt(np.mean(np.sum((pos_direct - final_pos) ** 2, axis=-1))))
    elapsed = time.perf_counter() - t0

    res = MotionResult(
        timestamps=cond.timestamps.copy(),
        fps=cond.fps,
        source_frame_ids=cond.source_frame_ids.copy(),
        skeleton=skel,
        local_rotations=final_lrot,
        root_positions=final_root,
        global_positions_fk=final_pos,
        global_positions_direct=pos_direct,
        backend_name="topx",
        condition_ref=dict(init.condition_ref),
        initial_pose_ref={"method": init.method, "metadata": dict(init.metadata)},
        backend_mask_stats={
            "feature_shape": [T, J, 17],
            "locked_cell_count": audit["locked_cell_count"],
            "locked_fraction": audit["locked_fraction"],
            "pos_channel_locked_fraction": audit["pos_channel_locked_fraction"],
            "rot_channel_locked_fraction": audit["rot_channel_locked_fraction"],
            "vel_channel_locked_count": audit["vel_channel_locked_count"],
            "kept_norm_max_err": round(kept_err, 8),
            "direct_minus_fk_rms": round(direct_fk_rms, 6),
            "degenerate_6d_count": int(np.asarray(dec.model_d6_degenerate).sum()),
        },
        action_description=cond.action_description if use_text else None,
        seed=seed,
        backend_config={
            "checkpoint": str(ckpt_path.name),
            "checkpoint_sha256": ckpt_sha,
            "joint_sem_file": str(joint_sem_path.name),
            "joint_sem_sha256": _sha256_file(joint_sem_path),
            "text_emb_source": text_source,
            "t_start_requested": t_start_req,
            "t_start_actual": t_s,
            "i_start": i_start,
            "steps": steps,
            "cfg_text": cfg_text,
            "apply_r5": bool(cfg.get("apply_r5", False)),
            "use_text_prompt": use_text,
            "device": device,
            "peak_vram_mb": round(peak_vram_mb, 2),
        },
        elapsed_s=round(elapsed, 4),
        warnings=[],
        limitations=[
            "TopX FK is driven solely by 3:9 world rest-delta rotations + root; non-root 0:3 positions are reported separately as global_positions_direct.",
            "Requires Llama-3 LLM2Vec semantic embeddings aligned with topx.pt.",
        ],
        metadata={"bone_length_audit": bl_audit},
    )
    save_result_bundle(res, args.out)


if __name__ == "__main__":
    main()
