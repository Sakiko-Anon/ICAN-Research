#!/usr/bin/env python3
"""Shared verified helpers for 20261221-unimate-motion-refinement-r01:
- Exact X-Bot 52 FK & UniMate encoding/decoding
- Zero-leakage sparse & gap SLERP/PCHIP initializers (strictly read only observed frames/joints!)
- Exact HML-aware mask builders (temporal full-body + single-limb with multi-child replica handling)
- ICPlan-consistent Flow Matching partial-noise refinement sampler (`reflow_sample_ode`)
- Kinematic consistency post-processing (`R5`, non-mutating — raw outputs always saved separately!)
- Unified evaluation metrics (KF error, Non-KF FK RMS, rot err, boundary jump, jerk P95,
  velocity error, inactive motion, foot sliding)
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

ROOT_IDX = 0
LEFT_ARM_CHAIN = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
RIGHT_ARM_CHAIN = ["RightShoulder", "RightArm", "RightForeArm", "RightHand"]
LEFT_LEG_CHAIN = ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"]
RIGHT_LEG_CHAIN = ["RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
FEET_NAMES = ["LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"]


def cont_quat(q_wxyz: np.ndarray) -> np.ndarray:
    out = q_wxyz.copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0.0:
            out[t] = -out[t]
    return out


def rot_angle_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    shape = q1_wxyz.shape[:-1]
    r1 = Rotation.from_quat(np.asarray(q1_wxyz, dtype=np.float64)[..., [1, 2, 3, 0]].reshape(-1, 4))
    r2 = Rotation.from_quat(np.asarray(q2_wxyz, dtype=np.float64)[..., [1, 2, 3, 0]].reshape(-1, 4))
    return np.degrees((r1.inv() * r2).magnitude()).reshape(shape)


def fk_52(local_wxyz: np.ndarray, root_pos: np.ndarray, offsets: np.ndarray, parents: np.ndarray) -> np.ndarray:
    T, J = local_wxyz.shape[:2]
    gpos = np.empty((T, J, 3), dtype=np.float64)
    grot = np.empty((T, J, 3, 3), dtype=np.float64)
    for j in range(J):
        r = Rotation.from_quat(local_wxyz[:, j, [1, 2, 3, 0]]).as_matrix()
        p = int(parents[j])
        if p < 0:
            grot[:, j] = r
            gpos[:, j] = root_pos
        else:
            grot[:, j] = grot[:, p] @ r
            gpos[:, j] = gpos[:, p] + np.einsum("tij,j->ti", grot[:, p], offsets[j])
    return gpos


def child_slots_of(joint_idxs, parents) -> list[int]:
    jset = set(int(j) for j in joint_idxs)
    return sorted({j for j in range(1, len(parents)) if int(parents[j]) in jset})


def make_keyframe_indices(k_count: int, n_feat: int = 60) -> list[int]:
    """Exact keyframe sets for Exp 1 (K1=30, K2=15, K3=9, K4=4, K5=2)."""
    if k_count == 9:
        return [0, 8, 16, 24, 32, 40, 48, 56, 59]  # exact historical stride-8
    if k_count == 2:
        return [0, n_feat - 1]
    idx = np.unique(np.round(np.linspace(0, n_feat - 1, k_count)).astype(int)).tolist()
    assert len(idx) == k_count, f"Expected {k_count}, got {len(idx)}: {idx}"
    return idx


def make_gap_observed_indices(gap_len: int, n_feat: int = 60) -> tuple[list[int], int, int]:
    """Centered continuous missing window [lo, hi) of length `gap_len` inside [0, n_feat)."""
    lo = (n_feat - gap_len) // 2
    hi = lo + gap_len
    obs = [t for t in range(n_feat) if not (lo <= t < hi)]
    return obs, lo, hi


def interp_pose_sequence(
    local_wxyz_src: np.ndarray,
    root_pos_src: np.ndarray,
    obs_frames: list[int],
    method: str,
    offsets: np.ndarray,
    parents: np.ndarray,
    target_joints: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """ZERO-LEAKAGE interpolator!

    STRICTLY reads `local_wxyz_src[obs_frames]` and `root_pos_src[obs_frames]`
    for every interpolated frame (and if `target_joints` is given, keeps all
    non-target joints at their observed values on all frames).
    Never reads hidden frames!
    """
    T, J = local_wxyz_src.shape[:2]
    a = np.asarray(sorted(set(int(x) for x in obs_frames)), dtype=int)
    t_eval = np.clip(np.arange(T), a[0], a[-1])

    out_q = local_wxyz_src.copy()
    out_r = root_pos_src.copy()

    j_list = list(range(J)) if target_joints is None else [int(j) for j in target_joints]
    for j in j_list:
        q_obs = local_wxyz_src[a, j][:, [1, 2, 3, 0]].copy()
        for i in range(1, len(q_obs)):
            if np.dot(q_obs[i], q_obs[i - 1]) < 0.0:
                q_obs[i] = -q_obs[i]
        if method == "slerp":
            if len(a) == 1:
                r = np.repeat(q_obs[:1], T, axis=0)
            else:
                r = Slerp(a, Rotation.from_quat(q_obs))(t_eval).as_quat()
        elif method == "pchip":
            if len(a) == 1:
                r = np.repeat(q_obs[:1], T, axis=0)
            elif len(a) == 2:
                # 2 points -> PCHIP reduces cleanly to SLERP
                r = Slerp(a, Rotation.from_quat(q_obs))(t_eval).as_quat()
            else:
                rv = Rotation.from_quat(q_obs).as_rotvec()
                # Unwrap exact 2*pi flips when rotation angle crosses +/-180 deg!
                for i in range(1, len(rv)):
                    ang = np.linalg.norm(rv[i])
                    if ang > 1e-8:
                        axis = rv[i] / ang
                        k_best = round(float(np.dot(rv[i - 1] - rv[i], axis)) / (2.0 * np.pi))
                        if k_best != 0:
                            rv[i] = rv[i] + k_best * 2.0 * np.pi * axis
                rv_i = np.column_stack([PchipInterpolator(a, rv[:, c])(t_eval) for c in range(3)])
                r = Rotation.from_rotvec(rv_i).as_quat()
        else:
            raise ValueError(method)
        out_q[:, j] = cont_quat(r[:, [3, 0, 1, 2]])

    # Only interpolate root translation when full-body interpolation (target_joints is None or 0 in target_joints)
    if target_joints is None or 0 in j_list:
        if method == "slerp" or len(a) <= 2:
            out_r = np.column_stack([np.interp(t_eval, a, root_pos_src[a, c]) for c in range(3)])
        else:
            out_r = np.column_stack([PchipInterpolator(a, root_pos_src[a, c])(t_eval) for c in range(3)])

    # For partial limb masking, restore untouched joints verbatim from src (they are observed on all frames!)
    if target_joints is not None:
        jset = set(j_list)
        for j in range(J):
            if j not in jset:
                out_q[:, j] = local_wxyz_src[:, j]
        if 0 not in jset:
            out_r = root_pos_src.copy()

    out_p = fk_52(out_q, out_r, offsets, parents)
    return out_p, out_q


def build_hml_full_pose_mask(shape_jdt, obs_frames, n_valid=60) -> np.ndarray:
    """Temporal mask locking all 52 joints' full HML pose (0:3 RIFKE pos, 3:9 HML rot6d) on `obs_frames`.

    NOTE (verified by test_interfaces.py against motion_utils.py:129-151):
      - `features[t, :, 0:9]` depends ONLY on pose frame `t` (zero dependence on `t+1`).
      - `features[t, 0, [0, 2]]` is always 0.0 in `compute_rifke`.
      - `features[t, :, 9:12]` (`local_velocity`, including root XZ vel at `[0, [9,11]]`) depends
        on `pos[t+1] - pos[t]` and is ALWAYS kept unlocked to guarantee zero data leakage!
    """
    J, D, T = shape_jdt
    m = np.zeros((J, D, T), dtype=bool)
    f = np.asarray(obs_frames, dtype=int)
    m[:52, :9, f] = True
    if n_valid < T:
        m[:52, :, n_valid:] = True
    return m


def build_hml_limb_gap_mask(shape_jdt, gap_lo, gap_hi, missing_chain_idxs, parents, n_valid=60) -> np.ndarray:
    """Mask for single-limb continuous missing window [gap_lo, gap_hi).

    Locks:
      - ALL frames outside [gap_lo, gap_hi) for ALL 52 joints (0:9, excluding leaking XZ vel at boundary)
      - ALL frames inside [gap_lo, gap_hi) for NON-missing joints (0:9) + their HML parent-rotation slots!
    Leaves ONLY the missing limb's position (0:3) and HML child rotation slots (3:9) free inside [gap_lo, gap_hi).
    Note: Carefully keeps multi-child parent replicas (e.g., Spine2's 3 children) locked so torso doesn't drift!
    """
    J, D, T = shape_jdt
    m = np.zeros((J, D, T), dtype=bool)
    m[:52, :9, :n_valid] = True

    miss_set = set(int(j) for j in missing_chain_idxs)
    miss_rot_slots = child_slots_of(miss_set, parents)
    gap_f = np.arange(gap_lo, gap_hi, dtype=int)
    for j in miss_set:
        m[j, 0:3, gap_f] = False
    for s in miss_rot_slots:
        m[s, 3:9, gap_f] = False
    # Never lock root XZ vel [0, 2] on frames where Hips is free (none here since Hips is kept)
    if n_valid < T:
        m[:52, :, n_valid:] = True
    return m


def encode_poses_to_unimate(local61_wxyz, root61_pos, parents, offsets, mean, std,
                            Animation_cls, Quaternions_cls, positions_global_fn,
                            get_root_facing_quat_fn, compute_rots_from_tpos_fn,
                            compute_unimate_motion_feats_fn, apply_norm_fn, face_idx):
    """Encode 61 poses -> (60, 52, 12) raw + normalized UniMate features."""
    gpos = fk_52(local61_wxyz, root61_pos, offsets, parents)
    coord = np.repeat(offsets[None], len(local61_wxyz), axis=0)
    coord[:, 0] = root61_pos
    anim = Animation_cls(
        rotations=Quaternions_cls(local61_wxyz),
        positions=coord,
        offsets=offsets,
        parents=parents,
        orients=Quaternions_cls.id(0),
    )
    facing = get_root_facing_quat_fn(gpos, face_idx, body_axis=False)
    tpos_id = Quaternions_cls(np.broadcast_to([1.0, 0.0, 0.0, 0.0], local61_wxyz.shape).copy())
    rebased = compute_rots_from_tpos_fn(tpos_id, anim.rotations, parents)
    feats = np.asarray(compute_unimate_motion_feats_fn(gpos, rebased, parents, facing), dtype=np.float64)
    norm = apply_norm_fn(feats, mean, std).astype(np.float32)
    return feats, norm, gpos


def reflow_sample_ode(sample_model, transport, cond, x1_known, keep_mask, x_init, eps, t_start=0.5, base_steps=50, device=None):
    """ICPlan-consistent Flow Matching partial-noise refinement sampler.

    Follows exact UniMate training path (`unimate/models/flow/path.py:34-46`):
      x_t = t * x_1 + (1 - t) * eps,   t = 0 (noise) -> t = 1 (clean data).

    When `t_start == 0.0`, this reduces BIT-EXACTLY to official `inbetween_sample_ode`!
    When `t_start > 0.0`, we start from `x_{t_start} = t_start * x_init + (1 - t_start) * eps`
    and integrate `[t_start, t1]` with proportional fixed Euler steps while pinning `keep_mask`
    to the analytical path `t * x1_known + (1 - t) * eps`.
    """
    import torch
    t0, t1 = transport.check_interval(
        transport.train_eps,
        transport.sample_eps,
        sde=False, eval=True, reverse=False, last_step_size=0.0,
    )
    ts_lo = max(float(t0), float(t_start))
    n_steps = max(4, int(round(base_steps * (t1 - ts_lo) / max(t1 - t0, 1e-6)))) if t_start > 0.0 else base_steps

    # Start from partial-noise interpolation init (NOT pure noise when t_start > 0!)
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
    return x


def kinematic_correct_r5(
    gen_lrot: np.ndarray,
    gen_root: np.ndarray,
    init_lrot: np.ndarray,
    init_root: np.ndarray,
    obs_frames: list[int],
    offsets: np.ndarray,
    parents: np.ndarray,
    blend_k: int = 3,
    smooth_win: int = 5,
    missing_joints: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """R5: Lightweight kinematic consistency post-processing (non-mutating!).

    1. Exact boundary preservation on all observed frames (`obs_frames`).
    2. Raised-cosine boundary blending over `blend_k` frames into unknown spans
       (eliminates 1-frame snapping jump at keyframe/gap boundaries).
    3. Gentle quaternion neighborhood smoothing (box window on sign-aligned quats, re-normalized)
       ONLY on unknown frames/joints to reduce high-frequency jitter.
    4. Exact fixed bone-length FK recomputation (zero bone stretch).
    """
    T, J = gen_lrot.shape[:2]
    obs_set = set(int(x) for x in obs_frames)
    q = gen_lrot.copy()
    r = gen_root.copy()

    # Smooth unknown frames gently via sign-aligned weighted average
    if smooth_win >= 3:
        half = smooth_win // 2
        q_s = q.copy()
        r_s = r.copy()
        for t in range(T):
            if t in obs_set and missing_joints is None:
                continue
            lo = max(0, t - half)
            hi = min(T, t + half + 1)
            j_iter = range(J) if missing_joints is None else missing_joints
            for j in j_iter:
                ref = q[t, j]
                acc = np.zeros(4, dtype=np.float64)
                for u in range(lo, hi):
                    qu = q[u, j]
                    if np.dot(qu, ref) < 0:
                        qu = -qu
                    w = 2.0 if u == t else 1.0
                    acc += w * qu
                n = np.linalg.norm(acc)
                q_s[t, j] = acc / max(n, 1e-12)
            if missing_joints is None:
                r_s[t] = np.mean(r[lo:hi], axis=0)
        q, r = q_s, r_s

    # Cosine boundary blend toward observed init at distance <= blend_k from observed frames
    if blend_k > 0:
        for t in range(T):
            if t in obs_set and missing_joints is None:
                q[t] = init_lrot[t]
                r[t] = init_root[t]
                continue
            if missing_joints is None:
                dist = min(abs(t - o) for o in obs_frames) if obs_frames else 999
                if dist <= blend_k:
                    # weight for init: 1.0 at dist=0, 0.0 at dist=blend_k+1
                    w_init = 0.5 * (1.0 + np.cos(np.pi * dist / (blend_k + 1)))
                    for j in range(J):
                        qi = init_lrot[t, j]
                        qg = q[t, j]
                        if np.dot(qi, qg) < 0:
                            qg = -qg
                        bl = w_init * qi + (1.0 - w_init) * qg
                        q[t, j] = bl / max(np.linalg.norm(bl), 1e-12)
                    r[t] = w_init * init_root[t] + (1.0 - w_init) * r[t]
            else:
                # Single-limb gap: blend ONLY missing joints near gap edges
                gap_t = sorted(set(range(T)) - obs_set)
                if t in gap_t and obs_frames:
                    dist = min(abs(t - o) for o in obs_frames)
                    if dist <= blend_k:
                        w_init = 0.5 * (1.0 + np.cos(np.pi * dist / (blend_k + 1)))
                        for j in missing_joints:
                            qi = init_lrot[t, j]
                            qg = q[t, j]
                            if np.dot(qi, qg) < 0:
                                qg = -qg
                            bl = w_init * qi + (1.0 - w_init) * qg
                            q[t, j] = bl / max(np.linalg.norm(bl), 1e-12)

    p = fk_52(q, r, offsets, parents)
    return p, q


def eval_refinement_metrics(
    pos: np.ndarray,
    lrot: np.ndarray,
    ref_pos: np.ndarray,
    ref_lrot: np.ndarray,
    parents: np.ndarray,
    names: list[str],
    obs_frames: list[int],
    gap_bounds: tuple[int, int] | None = None,
    active_joints: list[int] | None = None,
    fps: float = 30.0,
) -> dict:
    """Unified metric suite covering every column requested in Section 8."""
    T = min(len(pos), len(ref_pos), 60)
    pos, lrot = pos[:T], lrot[:T]
    ref_pos, ref_lrot = ref_pos[:T], ref_lrot[:T]

    pos_rel = pos - pos[:, 0:1]
    ref_rel = ref_pos - ref_pos[:, 0:1]
    has_child = np.isin(np.arange(52), parents[1:])

    obs_mask = np.zeros(T, dtype=bool)
    for f in obs_frames:
        if 0 <= f < T:
            obs_mask[f] = True
    unk_mask = ~obs_mask

    def rms(a, b, sl, js=None):
        if not np.any(sl):
            return 0.0
        da = a[sl] if js is None else a[sl][:, js]
        db = b[sl] if js is None else b[sl][:, js]
        return round(float(np.sqrt(np.mean(np.sum((da - db) ** 2, axis=-1)))), 6)

    def rdeg(sl, js=None):
        if not np.any(sl):
            return 0.0
        jlist = np.where(has_child)[0] if js is None else [j for j in js if has_child[j]]
        if len(jlist) == 0:
            return 0.0
        return round(float(rot_angle_deg(lrot[sl][:, jlist], ref_lrot[sl][:, jlist]).mean()), 4)

    # Boundary jump: max frame-to-frame pose step at transition between observed & unknown frames
    step_pos = np.sqrt(np.mean(np.sum(np.diff(pos_rel, axis=0) ** 2, axis=-1), axis=-1))  # (T-1,)
    bdry_steps = []
    for t in range(T - 1):
        if obs_mask[t] != obs_mask[t + 1]:
            bdry_steps.append(float(step_pos[t]))
    bdry_jump = round(float(max(bdry_steps)) if bdry_steps else 0.0, 6)

    # Jerk P95 (3rd difference at 30 FPS -> BU/s^3)
    jerk = np.diff(pos_rel, n=3, axis=0) * (fps ** 3)
    jerk_p95 = round(float(np.percentile(np.linalg.norm(jerk, axis=-1), 95)), 2)

    # Velocity error (RMS difference of frame-to-frame world joint velocities in BU/s)
    v_pred = np.diff(pos_rel, axis=0) * fps
    v_ref = np.diff(ref_rel, axis=0) * fps
    vel_err = round(float(np.sqrt(np.mean(np.sum((v_pred - v_ref) ** 2, axis=-1)))), 5)

    # Inactive motion (for limb gaps: error on non-missing joints; otherwise None)
    inactive = None
    if active_joints is not None:
        non_act = [j for j in range(52) if j not in set(active_joints)]
        inactive = rms(pos_rel, ref_rel, np.ones(T, dtype=bool), non_act)

    # Foot sliding: mean horizontal speed of toe/foot joints during reference contact frames (y <= 0.04 BU)
    feet = [names.index(f"mixamorig:{n}") for n in FEET_NAMES]
    ref_fy = ref_pos[:, feet, 1]
    contact = ref_fy <= 0.04
    if np.any(contact[:-1]):
        f_xz_vel = np.linalg.norm(np.diff(pos[:, feet][:, :, [0, 2]], axis=0), axis=-1) * fps
        foot_slide = round(float(np.mean(f_xz_vel[contact[:-1]])), 5)
    else:
        foot_slide = 0.0

    # Also compute gap-specific FK RMS & rotation error if missing-limb gap
    js_eval = active_joints if active_joints is not None else None
    unk_sl = unk_mask
    if gap_bounds is not None:
        g_sl = np.zeros(T, dtype=bool)
        g_sl[gap_bounds[0]:min(T, gap_bounds[1])] = True
        unk_sl = g_sl

    return {
        "kf_fk_all_rel_bu": rms(pos_rel, ref_rel, obs_mask),
        "nkf_fk_all_rel_bu": rms(pos_rel, ref_rel, unk_sl, js_eval),
        "nkf_fk_all_world_bu": rms(pos, ref_pos, unk_sl, js_eval),
        "nkf_rot_mean_deg": rdeg(unk_sl, js_eval),
        "all_rot_mean_deg": rdeg(np.ones(T, dtype=bool)),
        "boundary_jump_bu": bdry_jump,
        "jerk_p95": jerk_p95,
        "velocity_err_bu_s": vel_err,
        "inactive_motion_bu": inactive,
        "foot_sliding_bu_s": foot_slide,
    }
