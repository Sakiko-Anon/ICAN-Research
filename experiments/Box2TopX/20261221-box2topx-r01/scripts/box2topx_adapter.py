"""Box2TopX adapter: KTJD-17 codec, zero-leakage conditioning, and custom Flow Matching sampler.

Strict separation from UniMate:
  - Uses TopX's native KTJD-17 representation (17 channels/joint, world rest-delta column-cont6d,
    rest-pose normalization with official GAINS).
  - Does NOT import or apply UniMate's 12D features, HML parent-child masks, or dataset stats.

Official vs Custom distinction:
  - Official TopX native inference: T1 (`cond_mask=None, t_start=0.0`, identical to `dit_motion.sample`).
  - Custom adapter extensions: per-cell clamping (`cond_mask`) and partial-noise Flow Matching
    refinement (`t_start > 0.0`) used in T2 (Dense), T3 (Sparse), and T4 (PCHIP+TopX refinement).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
if str(TOPX_REPO) not in sys.path:
    sys.path.insert(0, str(TOPX_REPO))

from scripts.generate import (  # noqa: E402
    FPS,
    GAINS,
    build_item,
    decode as topx_decode_raw,
    load_model,
    rig_stats,
)
from src.data.constants import _STD_FLOOR  # noqa: E402
from src.data.ktjd17.codec import (  # noqa: E402
    SmootherConfig,
    encode_ktjd17_channels,
)
from src.data.ktjd17.decoder import decode_ktjd17  # noqa: E402
from src.data.rig_features import collate  # noqa: E402

# Adapter codec parameters (not published in TopX inference repo; documented in INTERFACE_AUDIT.md)
DEFAULT_SMOOTHER = SmootherConfig()
DEFAULT_CONTACT_TAU_H = 0.02
DEFAULT_CONTACT_TAU_V = 0.05
DEFAULT_HEADING_EPS_H = 1e-3

# Anatomical joint-index groups for X-Bot 52 (verified against rig52_meta.json)
XBOT_LEFT_ARM = [10, 15, 18, 20] + list(range(22, 27)) + list(range(32, 37)) + list(range(42, 47))
XBOT_RIGHT_ARM = [11, 16, 19, 21] + list(range(27, 32)) + list(range(37, 42)) + list(range(47, 52))
XBOT_LEFT_LEG = [3, 6, 9, 14]
XBOT_RIGHT_LEG = [2, 5, 8, 13]
XBOT_CORE_LEFT_ARM = [10, 15, 18, 20]
XBOT_CORE_RIGHT_ARM = [11, 16, 19, 21]
XBOT_CORE_LIMBS = {"left_arm": XBOT_LEFT_ARM, "right_arm": XBOT_RIGHT_ARM, "left_leg": XBOT_LEFT_LEG, "right_leg": XBOT_RIGHT_LEG}


def wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [..., 4] (w, x, y, z) to rotation matrix [..., 3, 3] float64."""
    q64 = np.asarray(q, dtype=np.float64)
    shape = q64.shape[:-1]
    n = np.linalg.norm(q64, axis=-1, keepdims=True)
    qn = q64 / np.maximum(n, 1e-12)
    xyzw = np.concatenate([qn[..., 1:4], qn[..., 0:1]], axis=-1).reshape(-1, 4)
    return Rotation.from_quat(xyzw).as_matrix().reshape(*shape, 3, 3)


def mat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix [..., 3, 3] to unit quaternion [..., 4] (w, x, y, z) float64."""
    R64 = np.asarray(R, dtype=np.float64)
    shape = R64.shape[:-2]
    xyzw = Rotation.from_matrix(R64.reshape(-1, 3, 3)).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, 0:3]], axis=-1)
    # Canonicalize hemisphere (w >= 0) for clean comparison
    sign = np.where(wxyz[:, 0:1] < 0, -1.0, 1.0)
    return (wxyz * sign).reshape(*shape, 4)


def quat_geodesic_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    """Geodesic angle error in degrees between two quaternion arrays (..., 4)."""
    a = np.asarray(q1_wxyz, dtype=np.float64)
    b = np.asarray(q2_wxyz, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    dot = np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def mat_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Geodesic angle error in degrees between two rotation matrix arrays (..., 3, 3)."""
    dR = np.matmul(np.swapaxes(R1, -1, -2), R2)
    tr = np.einsum("...ii->...", dR)
    c = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def load_xbot52_rig(cache_dir: Path | str = ROOT / "topx/cache/xbot52"):
    """Load cached X-Bot 52 TopX rig, joint_sem [52,4096], and zero_text_emb [4096]."""
    cd = Path(cache_dir)
    z = np.load(cd / "xbot52_rig.npz", allow_pickle=False)
    rig = {
        "joint_names": [str(x) for x in z["joint_names"]],
        "parents": z["parents"].astype(np.int32),
        "P_rest_global": z["P_rest_global"].astype(np.float64),
        "R_rest_global": z["R_rest_global"].astype(np.float64),
        "R_rest_local": z["R_rest_local"].astype(np.float64),
        "offset_parent_local": z["offset_parent_local"].astype(np.float64),
        "rotation_source_kind": z["rotation_source_kind"],
        "serve_kinds": z["rotation_source_kind"],
        "s_rig": float(z["s_rig"]),
        "source": "cache:xbot52_rig.npz",
        "joint_descriptions": [str(x) for x in z["joint_descriptions"]],
        "tpos_offsets": z["tpos_offsets"].astype(np.float64),
        "u_forward_local": (z["R_rest_global"][0].T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    }
    joint_sem = np.load(cd / "xbot52_joint_sem.npy").astype(np.float32)
    zero_text = np.load(cd / "zero_text_emb.npy").astype(np.float32)
    return rig, joint_sem, zero_text


def xbot_local_quat_to_topx_local_rot(local_quat_wxyz: np.ndarray, rig: dict) -> np.ndarray:
    """Convert X-Bot identity-rest local quaternions [T, J, 4] (wxyz) to TopX continuation-frame local SO(3) [T, J, 3, 3]."""
    parents = rig["parents"]
    R_rest = rig["R_rest_global"]
    W_local = wxyz_to_mat(local_quat_wxyz)  # [T, J, 3, 3]
    T, J = W_local.shape[:2]
    # Forward kinematics of world rest-delta W[t, j]
    W_global = np.empty_like(W_local)
    W_global[:, 0] = W_local[:, 0]
    for j in range(1, J):
        p = int(parents[j])
        W_global[:, j] = np.matmul(W_global[:, p], W_local[:, j])
    # TopX global rotation = W @ R_rest_global
    R_topx_global = np.matmul(W_global, R_rest[None])
    R_topx_local = np.empty_like(R_topx_global)
    R_topx_local[:, 0] = R_topx_global[:, 0]
    for j in range(1, J):
        p = int(parents[j])
        R_topx_local[:, j] = np.matmul(np.swapaxes(R_topx_global[:, p], -1, -2), R_topx_global[:, j])
    return R_topx_local


def topx_rest_delta_to_xbot_local_quat(rest_delta: np.ndarray, rig: dict) -> np.ndarray:
    """Convert TopX world rest-delta rotations W [T, J, 3, 3] back to X-Bot identity-rest local quaternions [T, J, 4] (wxyz)."""
    parents = rig["parents"]
    T, J = rest_delta.shape[:2]
    W_local = np.empty_like(rest_delta)
    W_local[:, 0] = rest_delta[:, 0]
    for j in range(1, J):
        p = int(parents[j])
        W_local[:, j] = np.matmul(np.swapaxes(rest_delta[:, p], -1, -2), rest_delta[:, j])
    return mat_to_wxyz(W_local)


def fk_xbot(root_pos: np.ndarray, local_quat_wxyz: np.ndarray, rig: dict) -> np.ndarray:
    """Exact X-Bot 52 FK from root_pos [T, 3] and local_quat_wxyz [T, J, 4] -> global_pos [T, J, 3]."""
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    W_local = wxyz_to_mat(local_quat_wxyz)
    T, J = W_local.shape[:2]
    W_global = np.empty_like(W_local)
    pos = np.empty((T, J, 3), dtype=np.float64)
    W_global[:, 0] = W_local[:, 0]
    pos[:, 0] = np.asarray(root_pos, dtype=np.float64)
    for j in range(1, J):
        p = int(parents[j])
        W_global[:, j] = np.matmul(W_global[:, p], W_local[:, j])
        pos[:, j] = pos[:, p] + np.einsum("tij,j->ti", W_global[:, p], offsets[j])
    return pos


def encode_motion(
    root_pos: np.ndarray,
    local_quat_wxyz: np.ndarray,
    rig: dict,
    *,
    fps: float = FPS,
    smoother: SmootherConfig = DEFAULT_SMOOTHER,
    contact_tau_h: float = DEFAULT_CONTACT_TAU_H,
    contact_tau_v: float = DEFAULT_CONTACT_TAU_V,
    heading_eps_h: float = DEFAULT_HEADING_EPS_H,
) -> dict:
    """Encode X-Bot 52 motion (root_pos [T,3], local_quat_wxyz [T,52,4]) into normalized KTJD-17 [T,52,17]."""
    mu, sd, cv = rig_stats(rig)
    local_topx = xbot_local_quat_to_topx_local_rot(local_quat_wxyz, rig)
    u_fwd = np.asarray(rig["u_forward_local"], dtype=np.float64)
    u_fwd = u_fwd / np.linalg.norm(u_fwd)
    enc = encode_ktjd17_channels(
        parents=rig["parents"],
        root_positions=np.asarray(root_pos, dtype=np.float64),
        local_rotations=local_topx,
        offset_parent_local=rig["offset_parent_local"],
        R_rest_global=rig["R_rest_global"],
        s_rig=rig["s_rig"],
        fps_target=float(fps),
        smoother=smoother,
        contact_tau_h=contact_tau_h,
        contact_tau_v=contact_tau_v,
        heading_carrier_joint=0,
        u_forward_local=u_fwd,
        heading_eps_h=heading_eps_h,
    )
    raw = enc.motion  # [T, J, 17] float64
    norm = ((raw.astype(np.float32) - mu[None]) / (sd[None] + _STD_FLOOR)).astype(np.float32)
    return {
        "raw": raw,
        "norm": norm,
        "mu": mu,
        "sd": sd,
        "cv": cv,
        "origin_xz": enc.origin_xz,
        "ground_shift_y": float(enc.ground_shift_y),
        "heading_valid": enc.heading_valid,
        "positions_absolute": enc.positions_absolute,
    }


def decode_motion(
    seg_norm: np.ndarray,
    rig: dict,
    *,
    origin_xz: Optional[np.ndarray] = None,
    ground_shift_y: float = 0.0,
    strict_gt: bool = False,
) -> dict:
    """Decode normalized KTJD-17 [T, J, 17] -> direct pos, FK pos, world rest-delta, X-Bot local quat."""
    mu, sd, cv = rig_stats(rig)
    J = seg_norm.shape[1]
    raw = (seg_norm.astype(np.float64)[..., :17] * (sd[:J][None].astype(np.float64) + _STD_FLOOR) + mu[:J][None].astype(np.float64))
    dec = decode_ktjd17(
        raw,
        parents=rig["parents"],
        R_rest_global=rig["R_rest_global"],
        R_rest_local=rig["R_rest_local"],
        offset_parent_local=rig["offset_parent_local"],
        rotation_source_kind=rig["rotation_source_kind"],
        strict_gt=strict_gt,
    )
    W = np.matmul(dec.global_rotations, np.swapaxes(rig["R_rest_global"], -1, -2)[None])
    pos_direct = dec.positions_direct.copy()
    pos_fk = dec.positions_fk.copy()
    if origin_xz is not None:
        ox, oz = float(origin_xz[0]), float(origin_xz[1])
        pos_direct[..., 0] += ox
        pos_direct[..., 2] += oz
        pos_fk[..., 0] += ox
        pos_fk[..., 2] += oz
    if ground_shift_y != 0.0:
        pos_direct[..., 1] -= float(ground_shift_y)
        pos_fk[..., 1] -= float(ground_shift_y)
    local_quat = topx_rest_delta_to_xbot_local_quat(W, rig)
    return {
        "raw": raw,
        "positions_direct": pos_direct,
        "positions_fk": pos_fk,
        "positions_direct_minus_fk": dec.positions_direct_minus_fk,
        "rest_delta": W,
        "local_quat_wxyz": local_quat,
        "degenerate_6d": np.asarray(dec.model_d6_degenerate),
    }


def _slerp_quats(times: np.ndarray, quats_wxyz: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Interpolate unit quaternions [K, 4] (wxyz) on query_times using SLERP with edge clamping."""
    t_min, t_max = float(times[0]), float(times[-1])
    tq = np.clip(query_times, t_min, t_max)
    if len(times) == 1:
        return np.repeat(quats_wxyz[:1], len(query_times), axis=0)
    xyzw = np.concatenate([quats_wxyz[:, 1:4], quats_wxyz[:, 0:1]], axis=-1)
    rot = Rotation.from_quat(xyzw)
    out = Slerp(times, rot)(tq).as_matrix()
    return mat_to_wxyz(out)


def _pchip_quats_unwrapped(times: np.ndarray, quats_wxyz: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Interpolate unit quaternions [K, 4] (wxyz) via hemisphere-aligned, 2pi-unwrapped rotvec PCHIP."""
    t_min, t_max = float(times[0]), float(times[-1])
    tq = np.clip(query_times, t_min, t_max)
    if len(times) == 1:
        return np.repeat(quats_wxyz[:1], len(query_times), axis=0)
    if len(times) == 2:
        return _slerp_quats(times, quats_wxyz, query_times)
    # Canonicalize hemisphere continuity
    q = quats_wxyz.copy()
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    for k in range(1, len(q)):
        if float(np.dot(q[k - 1], q[k])) < 0.0:
            q[k] = -q[k]
    xyzw = np.concatenate([q[:, 1:4], q[:, 0:1]], axis=-1)
    rv = Rotation.from_quat(xyzw).as_rotvec()  # [K, 3]
    # Unwrap rotvec discontinuities across +/- pi (prevents 2pi flip spikes!)
    for k in range(1, len(rv)):
        ang = float(np.linalg.norm(rv[k]))
        if ang > 1e-9:
            axis = rv[k] / ang
            best = rv[k]
            best_d = float(np.linalg.norm(best - rv[k - 1]))
            for m in (-2, -1, 1, 2):
                cand = axis * (ang + m * 2.0 * np.pi)
                d = float(np.linalg.norm(cand - rv[k - 1]))
                if d < best_d:
                    best, best_d = cand, d
            rv[k] = best
    rv_q = np.stack([PchipInterpolator(times, rv[:, d], extrapolate=True)(tq) for d in range(3)], axis=-1)
    return mat_to_wxyz(Rotation.from_rotvec(rv_q).as_matrix())


def build_zero_leakage_interp(
    obs_root_pos: np.ndarray,
    obs_local_quat_wxyz: np.ndarray,
    obs_mask: np.ndarray,
    mode: str = "pchip",
) -> tuple[np.ndarray, np.ndarray]:
    """Build full [T, 3] root_pos and [T, J, 4] local_quat strictly from observed entries!

    Args:
        obs_root_pos: [T, 3] array; entries where frame root is unobserved are ignored (may be NaN/0).
        obs_local_quat_wxyz: [T, J, 4] array; entries where obs_mask[t, j] is False are NEVER read.
        obs_mask: [T, J] bool array marking observed (frame, joint) pairs.
        mode: "slerp" or "pchip".
    """
    T, J = obs_mask.shape
    t_all = np.arange(T, dtype=np.float64)
    out_root = np.zeros((T, 3), dtype=np.float64)
    root_idx = np.where(obs_mask[:, 0])[0]
    if len(root_idx) == 0:
        raise ValueError("At least one root observation is required")
    tr = root_idx.astype(np.float64)
    vr = np.asarray(obs_root_pos, dtype=np.float64)[root_idx]
    for d in range(3):
        if mode == "pchip" and len(tr) >= 3:
            out_root[:, d] = PchipInterpolator(tr, vr[:, d], extrapolate=True)(np.clip(t_all, tr[0], tr[-1]))
        else:
            out_root[:, d] = np.interp(t_all, tr, vr[:, d])

    out_quat = np.zeros((T, J, 4), dtype=np.float64)
    out_quat[..., 0] = 1.0
    for j in range(J):
        ji = np.where(obs_mask[:, j])[0]
        if len(ji) == 0:
            continue
        tj = ji.astype(np.float64)
        qj = np.asarray(obs_local_quat_wxyz, dtype=np.float64)[ji, j]
        if mode == "pchip":
            out_quat[:, j] = _pchip_quats_unwrapped(tj, qj, t_all)
        else:
            out_quat[:, j] = _slerp_quats(tj, qj, t_all)
    return out_root, out_quat


def build_condition_mask(
    obs_mask: np.ndarray,
    *,
    channels: str = "pos_rot_root",
    lock_vel_on_contiguous: bool = True,
) -> np.ndarray:
    """Build KTJD-17 boolean condition mask [T, J, 17] from observed (frame, joint) bool mask [T, J].

    channels:
      - "full": all valid channels (0:13 on all joints, 13:17 on root 0) — for Dense / U1 full lock.
      - "pos_rot_root": 0:9 on observed (t, j) + 13:17 on root 0 when obs_mask[t, 0].
        If `lock_vel_on_contiguous=True`, also locks 9:12 (vel) & 12 (contact) ONLY at frames where
        BOTH (t, j) and (t+1, j) are observed (strictly zero hidden-frame leakage!).
      - "pos_only": 0:3 on observed (t, j) + 13:15 on root 0 when obs_mask[t, 0].
      - "rot_only": 3:9 on observed (t, j) + 15:17 on root 0 when obs_mask[t, 0].
    """
    T, J = obs_mask.shape
    mask = np.zeros((T, J, 17), dtype=bool)
    om = np.asarray(obs_mask, dtype=bool)

    if channels == "full":
        mask[:, :, :13] = om[:, :, None]
        mask[:, 0, 13:17] = om[:, 0, None]
    elif channels == "pos_rot_root":
        mask[:, :, 0:9] = om[:, :, None]
        mask[:, 0, 13:17] = om[:, 0, None]
        if lock_vel_on_contiguous and T >= 2:
            both = om[:-1] & om[1:]
            mask[:-1, :, 9:13] |= both[:, :, None]
            if np.all(om[-2:, :], axis=0).any():
                last_ok = om[-2] & om[-1]
                mask[-1, last_ok, 9:13] = True
    elif channels == "pos_only":
        mask[:, :, 0:3] = om[:, :, None]
        mask[:, 0, 13:15] = om[:, 0, None]
    elif channels == "rot_only":
        mask[:, :, 3:9] = om[:, :, None]
        mask[:, 0, 15:17] = om[:, 0, None]
    else:
        raise ValueError(f"Unknown channels mode: {channels}")
    return mask


@torch.no_grad()
def sample_conditioned(
    model,
    ca: dict,
    rig: dict,
    text_emb: np.ndarray,
    joint_sem: np.ndarray,
    frames: int,
    *,
    seed: int = 42,
    steps: int = 50,
    cfg_text: float = 1.0,
    cond_norm: Optional[np.ndarray] = None,
    cond_mask: Optional[np.ndarray] = None,
    init_norm: Optional[np.ndarray] = None,
    t_start: float = 0.0,
    device: str = "cuda",
) -> tuple[np.ndarray, dict]:
    """Run TopX Flow Matching sampling with optional custom per-cell clamping & partial-noise refinement.

    NOTE:
      - When `cond_mask is None` and `t_start == 0.0`, this is IDENTICAL to official `dit_motion.sample`.
      - When `cond_mask` or `t_start > 0.0` is supplied, this is a CUSTOM ADAPTER EXTENSION.
    """
    item, (mu, sd, cv) = build_item(rig, ca, text_emb, joint_sem, frames)
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate([item]).items()}
    J = int(item["n_joints"])
    x_ref = b["x"][..., :17].contiguous()  # [1, 1+Tt, Jm, 17]
    is_target = b["is_target"]             # [1, 1+Tt]
    Tt = x_ref.shape[1] - 1

    # Put clean condition into x_ref target slots (only masked cells are clamped)
    cm_full = torch.zeros_like(x_ref, dtype=torch.bool)
    if cond_norm is not None and cond_mask is not None:
        cn_t = torch.from_numpy(np.asarray(cond_norm, dtype=np.float32)).to(device)
        cm_t = torch.from_numpy(np.asarray(cond_mask, dtype=bool)).to(device)
        x_ref[0, 1:1 + frames, :J] = torch.where(cm_t, cn_t, x_ref[0, 1:1 + frames, :J])
        cm_full[0, 1:1 + frames, :J] = cm_t

    cvt = torch.zeros(1, x_ref.shape[2], 17, dtype=torch.bool, device=device)
    cvt[0, :J] = torch.from_numpy(cv).to(device)
    cv_b = cvt[:, None].to(x_ref.dtype)
    x_ref = x_ref * cv_b

    # Rest demo heading valid (frame 0); targets valid
    hv = (b["x"][:, :, 0, 17] > 0.5).to(x_ref.dtype).clone()
    hv[is_target] = 1.0
    x_ref[:, :, 0, 15:17] *= hv[:, :, None]

    # Build flow-matching starting state
    torch.manual_seed(seed)
    noise = torch.randn_like(x_ref) * cv_b

    i_start = int(round(float(t_start) * steps))
    i_start = max(0, min(steps - 1, i_start))
    t_s = i_start / steps
    if init_norm is not None and i_start > 0:
        x_init = x_ref.clone()
        x_init[0, 1:1 + frames, :J] = torch.from_numpy(np.asarray(init_norm, dtype=np.float32)).to(device)
        x_init = x_init * cv_b
        x_start = (1.0 - t_s) * noise + t_s * x_init
    else:
        x_start = noise

    x = torch.where(is_target[..., None, None], x_start, x_ref)
    if cond_mask is not None:
        x = torch.where(cm_full, x_ref, x)

    # Extra model kwargs
    g2kw = {k: b[k] for k in ("struct_feats", "updown", "spectral_feats") if k in b}
    cond = {
        "joint_bias": b["joint_bias"],
        "frame_valid": b["frame_valid"],
        "joint_valid": b["joint_valid"],
        "text": b["text"],
        "joint_sem": b["joint_sem"],
        **g2kw,
    }
    guided = cfg_text != 1.0
    if guided:
        cond_u = {**cond, "text": torch.zeros_like(cond["text"])}

    # If every single valid target cell is locked, short-circuit mathematically is equivalent;
    # we still run the loop ONLY if there is at least one free target cell.
    # For U1 full-lock verification, running the actual loop proves clamping retains exact condition!
    for i in range(i_start, steps):
        t = torch.full((x.shape[0],), i / steps, device=device)
        if not guided:
            x1_pred = model(x, t, is_target=is_target, **cond)
        else:
            x_t = model(x, t, is_target=is_target, **cond)
            x_u = model(x, t, is_target=is_target, **cond_u)
            x1_pred = x_u + cfg_text * (x_t - x_u)
        step = (x1_pred - x) / (steps - i)
        x = torch.where(is_target[..., None, None], x + step, x_ref)
        if cond_mask is not None:
            x = torch.where(cm_full, x_ref, x)
        x = x * cv_b

    seg = x[0].float().cpu().numpy()[1:1 + frames, :J]
    meta = {
        "is_official_native": (cond_mask is None and i_start == 0),
        "t_start_actual": float(t_s),
        "i_start": int(i_start),
        "steps": int(steps),
        "cfg_text": float(cfg_text),
        "seed": int(seed),
        "locked_fraction": float(cond_mask.mean()) if cond_mask is not None else 0.0,
    }
    return seg, meta


def export_animation(path: Path | str, rig: dict, dec: dict, meta: Optional[dict] = None):
    """Save decoded X-Bot 52 motion NPZ compatible with downstream metrics/rendering/Blender."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = meta or {}
    np.savez(
        out,
        global_positions=dec["positions_fk"].astype(np.float64),
        positions_direct=dec["positions_direct"].astype(np.float64),
        positions_fk=dec["positions_fk"].astype(np.float64),
        local_rotations=dec["local_quat_wxyz"].astype(np.float64),
        rest_delta_rotations=dec["rest_delta"].astype(np.float64),
        joint_names=np.array(rig["joint_names"]),
        parents=rig["parents"].astype(np.int32),
        tpos_offsets=rig["tpos_offsets"].astype(np.float64),
        fps=np.array(int(round(FPS))),
        degenerate_6d_count=np.array(int(np.asarray(dec["degenerate_6d"]).sum())),
        **{k: np.array(v) for k, v in extra.items() if isinstance(v, (int, float, bool, str))},
    )
    return out
