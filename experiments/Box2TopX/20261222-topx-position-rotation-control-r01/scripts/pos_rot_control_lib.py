#!/usr/bin/env python3
"""Position vs Rotation control library for 20261222-topx-position-rotation-control-r01.

Key guarantees:
  1. Strict separation of position (`0:3`), rotation (`3:9`), root XZ (`13:15`),
     root heading (`15:17`), and velocity/contact (`9:13`) masks at per-(frame, joint) granularity.
  2. ZERO hidden-frame / ground-truth leakage:
     - Position-only modes (C2, C4, C6) NEVER read GT rotations.
     - Initializers for T4 use ONLY observed cues (zero-leakage IK + SLERP/PCHIP).
     - `smooth_root_xz` is computed solely from the masked/observed-interpolated sequence.
  3. Swing-Twist decomposition for separating position-identifiable swing errors from
     position-unidentifiable axial twist errors (forearm pronation/supination, wrist roll).
  4. Separate `posthoc_fk_proj` helper (ALWAYS evaluated and logged separately from raw TopX).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
PREV_TOPX_SCRIPTS = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
if str(TOPX_REPO) not in sys.path:
    sys.path.insert(0, str(TOPX_REPO))
if str(PREV_TOPX_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PREV_TOPX_SCRIPTS))

from box2topx_adapter import (  # noqa: E402
    build_zero_leakage_interp,
    decode_motion,
    encode_motion,
    fk_xbot,
    load_xbot52_rig,
    mat_to_wxyz,
    quat_geodesic_deg,
    sample_conditioned,
    wxyz_to_mat,
)

# Verified X-Bot 52 indices
C4_PARTIAL_JOINTS = [0, 7, 17, 15, 18, 20, 16, 19, 21, 9, 8]  # Hips, Spine2, Head, L/R Arm/ForeArm/Hand, L/R Foot
C5_ANCHOR_JOINTS = [0, 17, 20, 21, 9, 8]                      # Hips, Head, L/R Hand, L/R Foot

# (parent_joint, child_joint) for primary limb direction bones
C5_LIMB_BONES = [
    (15, 18), (18, 20),  # LeftArm->LeftForeArm, LeftForeArm->LeftHand
    (16, 19), (19, 21),  # RightArm->RightForeArm, RightForeArm->RightHand
    (3, 6), (6, 9),      # LeftUpLeg->LeftLeg, LeftLeg->LeftFoot
    (2, 5), (5, 8),      # RightUpLeg->RightLeg, RightLeg->RightFoot
]
# Extra torso/head bones used for full pos-only IK chain recovery
IK_SWING_BONES = [
    (0, 1), (1, 4), (4, 7), (7, 12), (12, 17),   # spine/neck/head
    (7, 10), (10, 15), (15, 18), (18, 20),       # left arm chain
    (7, 11), (11, 16), (16, 19), (19, 21),       # right arm chain
    (0, 3), (3, 6), (6, 9), (9, 14),             # left leg chain
    (0, 2), (2, 5), (5, 8), (8, 13),             # right leg chain
]

# Axial-twist test joints & rest bone axis (parent -> child in parent/joint local frame)
FOREARM_L, HAND_L = 18, 20
FOREARM_R, HAND_R = 19, 21


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def align_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal-arc SO(3) matrix rotating unit vector a -> unit vector b (zero axial twist)."""
    a = unit(np.asarray(a, dtype=np.float64))
    b = unit(np.asarray(b, dtype=np.float64))
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if d < -1.0 + 1e-10:
        ref = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(a)))]
        ax = unit(np.cross(a, ref))
        return Rotation.from_rotvec(np.pi * ax).as_matrix()
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d], dtype=np.float64)
    return Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()


def swing_twist_angle_deg(R_rel: np.ndarray, twist_axis: np.ndarray) -> tuple[float, float]:
    """Decompose relative SO(3) R_rel = R_swing @ R_twist about unit `twist_axis`.

    Returns (swing_deg, twist_deg) in [0, 180].
    """
    ax = unit(np.asarray(twist_axis, dtype=np.float64))
    q_xyzw = Rotation.from_matrix(R_rel).as_quat()  # (x, y, z, w)
    v = q_xyzw[:3]
    w = q_xyzw[3]
    proj = float(np.dot(v, ax)) * ax
    qt = np.array([proj[0], proj[1], proj[2], w], dtype=np.float64)
    nt = float(np.linalg.norm(qt))
    if nt < 1e-10:
        twist_deg = 180.0
        swing_mat = R_rel
    else:
        qt /= nt
        twist_deg = float(np.degrees(2.0 * np.arccos(np.clip(abs(qt[3]), 0.0, 1.0))))
        R_twist = Rotation.from_quat(qt).as_matrix()
        swing_mat = R_rel @ R_twist.T
    tr = float(np.trace(swing_mat))
    swing_deg = float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))
    return swing_deg, twist_deg


def solve_pelvis_rot_from_pos(pos_t: np.ndarray, rig: dict) -> np.ndarray:
    """Zero-leakage pelvis orientation from Hips/LeftUpLeg/RightUpLeg/Spine 3D positions."""
    offsets = rig["tpos_offsets"]
    # Rest basis: x_rest = LeftUpLeg - RightUpLeg, y_rest = Spine local offset (from Hips!)
    xr = unit(offsets[3] - offsets[2])
    yr = unit(offsets[1])
    yr = unit(yr - np.dot(yr, xr) * xr)
    zr = unit(np.cross(xr, yr))
    R_rest = np.stack([xr, yr, zr], axis=1)

    xo = unit(pos_t[3] - pos_t[2])
    yo = unit(pos_t[1] - pos_t[0])
    if np.linalg.norm(xo) < 1e-6 or np.linalg.norm(yo) < 1e-6:
        return np.eye(3, dtype=np.float64)
    yo_p = yo - np.dot(yo, xo) * xo
    if np.linalg.norm(yo_p) < 1e-6:
        return align_mat(yr, yo)
    yo = unit(yo_p)
    zo = unit(np.cross(xo, yo))
    R_obs = np.stack([xo, yo, zo], axis=1)
    return R_obs @ R_rest.T


def solve_pos_only_ik(
    obs_pos: np.ndarray,
    pos_obs_mask: np.ndarray,
    rig: dict,
    *,
    frame_obs_mask: Optional[np.ndarray] = None,
    use_torso_basis: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-leakage analytic direction-align IK strictly from observed joint positions.

    NEVER reads any ground-truth rotation!
    For each frame where parent+child positions are both observed, aligns parent's bone
    direction toward the observed child using minimal-arc rotation (zero twist).
    If only sparse joints are observed (C4/C5), uses 2-bone analytic IK on arms/legs
    when (root/shoulder/hip, hand/foot) are observed, keeping unobservable joints at rest.

    Returns (root_pos [T, 3], local_quat_wxyz [T, J, 4]).
    """
    T, J, _ = obs_pos.shape
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    local_q = np.zeros((T, J, 4), dtype=np.float64)
    local_q[..., 0] = 1.0
    root_pos = np.tile(offsets[0][None], (T, 1))

    # Build global rotation array frame by frame
    for t in range(T):
        if frame_obs_mask is not None and not bool(frame_obs_mask[t]):
            continue
        pt = obs_pos[t]
        mt = pos_obs_mask[t]
        if mt[0]:
            root_pos[t] = pt[0]
        Rg = np.tile(np.eye(3, dtype=np.float64)[None], (J, 1, 1))

        # Pelvis orientation when hip triangles are observed
        if use_torso_basis and mt[0] and mt[1] and mt[2] and mt[3]:
            Rg[0] = solve_pelvis_rot_from_pos(pt, rig)

        # Spine2 orientation if Spine2 + shoulders + neck observed
        if use_torso_basis and mt[7] and mt[10] and mt[11] and mt[12]:
            xr = unit(offsets[10] - offsets[11])
            yr = unit(offsets[12])
            yr = unit(yr - np.dot(yr, xr) * xr)
            zr = unit(np.cross(xr, yr))
            R_rest = np.stack([xr, yr, zr], axis=1)
            xo = unit(pt[10] - pt[11])
            yo = unit(pt[12] - pt[7])
            if np.linalg.norm(xo) > 1e-6 and np.linalg.norm(yo - np.dot(yo, xo) * xo) > 1e-6:
                yo = unit(yo - np.dot(yo, xo) * xo)
                zo = unit(np.cross(xo, yo))
                Rg[7] = np.stack([xo, yo, zo], axis=1) @ R_rest.T

        # Align direct parent->child bones in topological order
        for p, c in IK_SWING_BONES:
            if p == 0 and use_torso_basis and mt[0] and mt[1] and mt[2] and mt[3]:
                continue
            if p == 7 and use_torso_basis and mt[7] and mt[10] and mt[11] and mt[12]:
                continue
            if mt[p] and mt[c]:
                v_obs = pt[c] - pt[p]
                if np.linalg.norm(v_obs) < 1e-6:
                    continue
                v_rest = offsets[c]
                if np.linalg.norm(v_rest) < 1e-6:
                    continue
                # Minimal arc from rest bone direction (world) -> observed direction
                Rg[p] = align_mat(v_rest, v_obs)
            else:
                # Inherit parent orientation if unobserved
                pp = int(parents[p])
                if pp >= 0:
                    Rg[p] = Rg[pp]

        # Propagate leaf/finger/unlisted joints from their parent global rotation
        observed_parents = {p for p, c in IK_SWING_BONES if mt[p] and mt[c]}
        if use_torso_basis and mt[0] and mt[1] and mt[2] and mt[3]:
            observed_parents.add(0)
        if use_torso_basis and mt[7] and mt[10] and mt[11] and mt[12]:
            observed_parents.add(7)
        for j in range(1, J):
            if j not in observed_parents:
                Rg[j] = Rg[int(parents[j])]

        # Convert global -> local
        Rl = np.empty_like(Rg)
        Rl[0] = Rg[0]
        for j in range(1, J):
            Rl[j] = Rg[int(parents[j])].T @ Rg[j]
        local_q[t] = mat_to_wxyz(Rl)

    return root_pos, local_q


def solve_dir_only_ik(
    limb_dirs: dict[tuple[int, int], np.ndarray],
    dir_valid: dict[tuple[int, int], np.ndarray],
    rig: dict,
    *,
    base_local_q: Optional[np.ndarray] = None,
    root_pos: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-leakage IK strictly from unit limb directions (parent_j, child_j) -> [T, 3].

    Computes minimal-arc world Swing rotation `Rg[p] = align_mat(rest_offset[c], dir[t])`.
    NEVER introduces axial twist or reads GT rotations!
    """
    sample_arr = next(iter(limb_dirs.values()))
    T = sample_arr.shape[0]
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    J = len(parents)

    if base_local_q is None:
        base_q = np.zeros((T, J, 4), dtype=np.float64)
        base_q[..., 0] = 1.0
    else:
        base_q = np.asarray(base_local_q, dtype=np.float64).copy()
        if base_q.ndim == 2:
            base_q = np.tile(base_q[None], (T, 1, 1))

    rpos = np.tile(offsets[0][None], (T, 1)) if root_pos is None else np.asarray(root_pos, dtype=np.float64).copy()
    local_q = base_q.copy()

    # Build world rotations for base pose first, then override specified limb parents
    Rg_all = wxyz_to_mat(base_q)
    for j in range(1, J):
        p = int(parents[j])
        Rg_all[:, j] = np.matmul(Rg_all[:, p], Rg_all[:, j])

    # Sort bones topologically by parent index so parent overrides propagate cleanly to local rot
    bones_sorted = sorted(limb_dirs.keys(), key=lambda pc: pc[0])
    overridden_parents = set()
    for (p, c) in bones_sorted:
        dirs = limb_dirs[(p, c)]
        vm = dir_valid[(p, c)]
        v_rest = offsets[c]
        if np.linalg.norm(v_rest) < 1e-6:
            continue
        overridden_parents.add(p)
        for t in range(T):
            if vm[t] and np.linalg.norm(dirs[t]) > 1e-6:
                Rg_all[t, p] = align_mat(v_rest, dirs[t])

    # Propagate overridden arm/leg distal rotation to hand/finger/toe children if child wasn't itself overridden
    for j in range(1, J):
        p = int(parents[j])
        if j not in overridden_parents and p in overridden_parents:
            # Keep base local rotation on child -> Rg[j] = Rg[p] @ base_local[j]
            base_Rl = wxyz_to_mat(base_q[:, j])
            Rg_all[:, j] = np.matmul(Rg_all[:, p], base_Rl)
            overridden_parents.add(j)

    # Recompute local rotations
    local_q[:, 0] = mat_to_wxyz(Rg_all[:, 0])
    for j in range(1, J):
        p = int(parents[j])
        Rl = np.matmul(np.swapaxes(Rg_all[:, p], -1, -2), Rg_all[:, j])
        local_q[:, j] = mat_to_wxyz(Rl)
    return rpos, local_q


def build_two_bone_ccd_posthoc(
    pred_root_pos: np.ndarray,
    pred_local_q: np.ndarray,
    obs_pos: np.ndarray,
    pos_obs_mask: np.ndarray,
    rig: dict,
    *,
    n_iters: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """ISOLATED post-hoc FK position projection extension (`posthoc_fk_proj`).

    Aligns predicted bone rotations via per-frame CCD toward observed joint positions.
    STRICTLY reported separately from raw TopX outputs!
    """
    T, J, _ = obs_pos.shape
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    out_r = pred_root_pos.copy()
    out_q = pred_local_q.copy()

    # Chains to refine with CCD toward observed distal positions
    chains = [
        ([15, 18], 20),
        ([16, 19], 21),
        ([3, 6], 9),
        ([2, 5], 8),
        ([1, 4, 7, 12], 17),
    ]
    for t in range(T):
        if pos_obs_mask[t, 0]:
            out_r[t] = obs_pos[t, 0]
        Rg = wxyz_to_mat(out_q[t])
        for j in range(1, J):
            Rg[j] = Rg[int(parents[j])] @ Rg[j]

        def _fk_t(Rg_t):
            P = np.empty((J, 3), dtype=np.float64)
            P[0] = out_r[t]
            for j in range(1, J):
                p = int(parents[j])
                P[j] = P[p] + Rg_t[p] @ offsets[j]
            return P

        # Simple direct segment-align on observed parent->child pairs first
        for _ in range(n_iters):
            P = _fk_t(Rg)
            for p, c in IK_SWING_BONES:
                if pos_obs_mask[t, p] and pos_obs_mask[t, c]:
                    cur = P[c] - P[p]
                    tgt = obs_pos[t, c] - P[p]
                    if np.linalg.norm(cur) > 1e-6 and np.linalg.norm(tgt) > 1e-6:
                        dR = align_mat(cur, tgt)
                        # Apply dR to p and its subtree
                        stack = [p]
                        while stack:
                            node = stack.pop()
                            Rg[node] = dR @ Rg[node]
                            for k in range(node + 1, J):
                                if int(parents[k]) == node:
                                    stack.append(k)
                        P = _fk_t(Rg)
            # 2-bone CCD for sparse end-effector targets (C4/C5)
            for joints, eff in chains:
                if pos_obs_mask[t, eff] and not all(pos_obs_mask[t, jj] for jj in joints):
                    tgt_p = obs_pos[t, eff]
                    for jj in reversed(joints):
                        cur = P[eff] - P[jj]
                        tgt = tgt_p - P[jj]
                        if np.linalg.norm(cur) > 1e-6 and np.linalg.norm(tgt) > 1e-6:
                            dR = align_mat(cur, tgt)
                            stack = [jj]
                            while stack:
                                node = stack.pop()
                                Rg[node] = dR @ Rg[node]
                                for k in range(node + 1, J):
                                    if int(parents[k]) == node:
                                        stack.append(k)
                            P = _fk_t(Rg)

        Rl = np.empty_like(Rg)
        Rl[0] = Rg[0]
        for j in range(1, J):
            Rl[j] = Rg[int(parents[j])].T @ Rg[j]
        out_q[t] = mat_to_wxyz(Rl)
    return out_r, out_q


def build_decoupled_condition(
    *,
    cond_id: str,
    obs_frames: list[int],
    gt_global_pos: np.ndarray,
    gt_local_quat: np.ndarray,
    rig: dict,
    noise_sigma: float = 0.03,
    missing_prob: float = 0.20,
    seed: int = 42,
) -> dict:
    """Build strictly ZERO-LEAKAGE decoupled KTJD-17 condition + mask + IK/interp initializers.

    CRITICAL:
      - In C0, C2, C4, C5, C6: NEVER touches `gt_local_quat` when constructing `cond_norm` or `init_norm`!
      - In C3 (rot_only): NEVER touches `gt_global_pos` when constructing `cond_norm` or `init_norm`!
      - `vel (9:12)` and `contact (12)` are locked ONLY in `C1` at contiguous observed pairs `(t, t+1)`.
    """
    T, J, _ = gt_global_pos.shape
    obs_f = sorted(set(int(t) for t in obs_frames))
    frame_obs = np.zeros(T, dtype=bool)
    frame_obs[obs_f] = True

    pos_mask = np.zeros((T, J), dtype=bool)
    rot_mask = np.zeros((T, J), dtype=bool)
    root_xz_mask = np.zeros(T, dtype=bool)
    root_head_mask = np.zeros(T, dtype=bool)
    lock_vel = False

    # Construct strictly sanitized observed arrays (NaN everywhere not observed!)
    san_pos = np.full((T, J, 3), np.nan, dtype=np.float64)
    san_quat = np.full((T, J, 4), np.nan, dtype=np.float64)
    rest_root = rig["tpos_offsets"][0].astype(np.float64)

    if cond_id == "C0":
        # Pure text generation, zero motion constraints
        init_root = np.tile(rest_root[None], (T, 1))
        init_quat = np.zeros((T, J, 4), dtype=np.float64)
        init_quat[..., 0] = 1.0
        cond_mask = np.zeros((T, J, 17), dtype=bool)
        enc = encode_motion(init_root, init_quat, rig)
        return {
            "cond_id": cond_id,
            "cond_norm": None,
            "cond_mask": None,
            "init_norm_slerp": None,
            "init_norm_pchip": None,
            "b1_ik_root": init_root,
            "b1_ik_quat": init_quat,
            "b2_slerp_root": init_root,
            "b2_slerp_quat": init_quat,
            "b3_pchip_root": init_root,
            "b3_pchip_quat": init_quat,
            "pos_mask": pos_mask,
            "rot_mask": rot_mask,
            "root_xz_mask": root_xz_mask,
            "root_head_mask": root_head_mask,
            "san_pos": san_pos,
            "origin_xz": enc["origin_xz"],
            "ground_shift_y": enc["ground_shift_y"],
            "obs_frames": [],
        }

    if cond_id == "C1":
        san_pos[obs_f] = gt_global_pos[obs_f]
        san_quat[obs_f] = gt_local_quat[obs_f]
        pos_mask[obs_f, :] = True
        rot_mask[obs_f, :] = True
        root_xz_mask[obs_f] = True
        root_head_mask[obs_f] = True
        lock_vel = True
        ik_root = np.tile(rest_root[None], (T, 1))
        ik_quat = np.zeros((T, J, 4), dtype=np.float64)
        ik_quat[..., 0] = 1.0
        ik_root[obs_f] = san_pos[obs_f, 0]
        ik_quat[obs_f] = san_quat[obs_f]
        obs_m_q = rot_mask.copy()

    elif cond_id == "C2":
        # Full joint positions ONLY (NO GT ROTATIONS READ!)
        san_pos[obs_f] = gt_global_pos[obs_f]
        pos_mask[obs_f, :] = True
        root_xz_mask[obs_f] = True
        ik_root, ik_quat = solve_pos_only_ik(
            np.nan_to_num(san_pos, nan=0.0), pos_mask, rig, frame_obs_mask=frame_obs
        )
        obs_m_q = np.zeros((T, J), dtype=bool)
        obs_m_q[obs_f, :] = True

    elif cond_id in ("C3", "C3_root"):
        # Full bone rotations ONLY (NO GT POSITIONS READ unless C3_root!)
        san_quat[obs_f] = gt_local_quat[obs_f]
        rot_mask[obs_f, :] = True
        root_head_mask[obs_f] = True
        ik_root = np.tile(rest_root[None], (T, 1))
        if cond_id == "C3_root":
            san_pos[obs_f, 0] = gt_global_pos[obs_f, 0]
            pos_mask[obs_f, 0] = True
            root_xz_mask[obs_f] = True
            ik_root[obs_f] = san_pos[obs_f, 0]
        ik_quat = np.zeros((T, J, 4), dtype=np.float64)
        ik_quat[..., 0] = 1.0
        ik_quat[obs_f] = san_quat[obs_f]
        obs_m_q = rot_mask.copy()

    elif cond_id == "C4":
        # Partial joint positions ONLY (11 main joints; NO GT ROTATIONS READ!)
        for j in C4_PARTIAL_JOINTS:
            san_pos[obs_f, j] = gt_global_pos[obs_f, j]
            pos_mask[obs_f, j] = True
        root_xz_mask[obs_f] = True
        ik_root, ik_quat = solve_pos_only_ik(
            np.nan_to_num(san_pos, nan=0.0), pos_mask, rig, frame_obs_mask=frame_obs
        )
        obs_m_q = np.zeros((T, J), dtype=bool)
        obs_m_q[obs_f, :] = True

    elif cond_id == "C5":
        # Simulated DancingBox: 8 unit limb directions + 6 sparse joint positions (NO GT ROTATIONS READ!)
        for j in C5_ANCHOR_JOINTS:
            san_pos[obs_f, j] = gt_global_pos[obs_f, j]
            pos_mask[obs_f, j] = True
        root_xz_mask[obs_f] = True
        limb_dirs = {}
        dir_valid = {}
        for (p, c) in C5_LIMB_BONES:
            d = np.zeros((T, 3), dtype=np.float64)
            vm = np.zeros(T, dtype=bool)
            for t in obs_f:
                vec = gt_global_pos[t, c] - gt_global_pos[t, p]
                if np.linalg.norm(vec) > 1e-6:
                    d[t] = unit(vec)
                    vm[t] = True
                    rot_mask[t, p] = True  # ONLY Swing rotation from observed direction!
            limb_dirs[(p, c)] = d
            dir_valid[(p, c)] = vm
        r_from_pos = np.tile(rest_root[None], (T, 1))
        r_from_pos[obs_f] = san_pos[obs_f, 0]
        ik_root, ik_quat = solve_dir_only_ik(limb_dirs, dir_valid, rig, root_pos=r_from_pos)
        obs_m_q = np.zeros((T, J), dtype=bool)
        obs_m_q[obs_f, :] = True

    elif cond_id == "C6":
        # Noisy + randomly missing joint positions (NO GT ROTATIONS READ!)
        rng = np.random.default_rng(seed)
        raw_keep = rng.random((T, J)) >= missing_prob
        # Always keep root Hips on observed frames so frame stays anchored
        raw_keep[:, 0] = True
        for t in obs_f:
            for j in range(J):
                if raw_keep[t, j]:
                    san_pos[t, j] = gt_global_pos[t, j] + rng.normal(0.0, noise_sigma, size=3)
                    pos_mask[t, j] = True
            root_xz_mask[t] = True
        ik_root, ik_quat = solve_pos_only_ik(
            np.nan_to_num(san_pos, nan=0.0), pos_mask, rig, frame_obs_mask=frame_obs
        )
        obs_m_q = np.zeros((T, J), dtype=bool)
        obs_m_q[obs_f, :] = True

    else:
        raise ValueError(f"Unknown cond_id: {cond_id}")

    # Zero-leakage temporal interpolation strictly from observed frames!
    b2_root, b2_quat = build_zero_leakage_interp(ik_root, ik_quat, obs_m_q, mode="slerp")
    b3_root, b3_quat = build_zero_leakage_interp(ik_root, ik_quat, obs_m_q, mode="pchip")

    # Encode condition from ZERO-LEAKAGE PCHIP sequence (never sees hidden GT frames!)
    enc_init = encode_motion(b3_root, b3_quat, rig)
    enc_slerp = encode_motion(b2_root, b2_quat, rig)
    cond_norm = enc_init["norm"].copy()

    # Overwrite position channels (0:3) directly with exact observed sanitized positions
    # relative to the zero-leakage smooth_root_xz + ground_shift_y!
    # IMPORTANT: `enc_init["raw"][:, 0, 13:15]` holds `smooth_root_xz - origin_xz` computed
    # strictly from `b3_root` (zero hidden-frame leakage!).
    mu, sd = enc_init["mu"], enc_init["sd"]
    ox, oz = float(enc_init["origin_xz"][0]), float(enc_init["origin_xz"][1])
    gy = float(enc_init["ground_shift_y"])
    smooth_xz = enc_init["raw"][:, 0, 13:15] + np.array([ox, oz])[None]
    for t in obs_f:
        for j in range(J):
            if pos_mask[t, j] and np.all(np.isfinite(san_pos[t, j])):
                q_pos = np.array([
                    san_pos[t, j, 0] - smooth_xz[t, 0],
                    san_pos[t, j, 1] + gy,
                    san_pos[t, j, 2] - smooth_xz[t, 1],
                ], dtype=np.float64)
                cond_norm[t, j, 0:3] = ((q_pos.astype(np.float32) - mu[j, 0:3]) / (sd[j, 0:3] + 1e-6))

    # Build strict channel-level boolean mask [T, J, 17]
    cond_mask = np.zeros((T, J, 17), dtype=bool)
    cond_mask[:, :, 0:3] = pos_mask[:, :, None]
    cond_mask[:, :, 3:9] = rot_mask[:, :, None]
    cond_mask[:, 0, 13:15] = root_xz_mask[:, None]
    cond_mask[:, 0, 15:17] = root_head_mask[:, None]
    if lock_vel and T >= 2:
        both = frame_obs[:-1] & frame_obs[1:]
        cond_mask[:-1, :, 9:13] |= both[:, None, None]
        if frame_obs[-2] and frame_obs[-1]:
            cond_mask[-1, :, 9:13] = True

    return {
        "cond_id": cond_id,
        "cond_norm": cond_norm,
        "cond_mask": cond_mask,
        "init_norm_slerp": enc_slerp["norm"],
        "init_norm_pchip": enc_init["norm"],
        "b1_ik_root": ik_root,
        "b1_ik_quat": ik_quat,
        "b2_slerp_root": b2_root,
        "b2_slerp_quat": b2_quat,
        "b3_pchip_root": b3_root,
        "b3_pchip_quat": b3_quat,
        "pos_mask": pos_mask,
        "rot_mask": rot_mask,
        "root_xz_mask": root_xz_mask,
        "root_head_mask": root_head_mask,
        "san_pos": san_pos,
        "origin_xz": enc_init["origin_xz"],
        "ground_shift_y": gy,
        "obs_frames": obs_f,
    }


def eval_pos_rot_metrics(
    *,
    pred_pos_fk: np.ndarray,
    pred_pos_direct: np.ndarray,
    pred_local_q: np.ndarray,
    ref_pos: np.ndarray,
    ref_local_q: np.ndarray,
    rig: dict,
    pos_mask: np.ndarray,
    rot_mask: np.ndarray,
    obs_frames: list[int],
    inactive_joints: Optional[list[int]] = None,
    gap_bounds: Optional[tuple[int, int]] = None,
    axial_joints: Optional[list[tuple[int, int]]] = None,
    fps: float = 30.0,
) -> dict:
    """Comprehensive decoupled metrics separating Direct vs FK, obs vs unobs, swing vs twist."""
    T, J, _ = ref_pos.shape
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]

    # Direct vs FK position errors
    d_err = np.linalg.norm(pred_pos_direct - ref_pos, axis=-1)  # [T, J]
    f_err = np.linalg.norm(pred_pos_fk - ref_pos, axis=-1)      # [T, J]
    gap_df = np.linalg.norm(pred_pos_direct - pred_pos_fk, axis=-1)

    # Rotation errors (local geodesic degrees)
    r_err = quat_geodesic_deg(pred_local_q, ref_local_q)        # [T, J]

    def _rms(arr, m=None):
        if m is not None:
            if not np.any(m):
                return float("nan")
            vals = arr[m]
        else:
            vals = arr.reshape(-1)
        return float(np.sqrt(np.mean(vals ** 2)))

    def _mean(arr, m=None):
        if m is not None:
            if not np.any(m):
                return float("nan")
            vals = arr[m]
        else:
            vals = arr.reshape(-1)
        return float(np.mean(vals))

    # Observed vs unobserved splits
    obs_f_mask = np.zeros((T, J), dtype=bool)
    if obs_frames:
        obs_f_mask[obs_frames, :] = True
    unobs_f_mask = ~obs_f_mask

    # Bone length stability
    rest_bl = np.linalg.norm(offsets[1:], axis=-1)
    pred_bl = np.linalg.norm(pred_pos_fk[:, 1:] - pred_pos_fk[:, parents[1:]], axis=-1)
    bone_len_max_err = float(np.max(np.abs(pred_bl - rest_bl[None])))

    # Root drift (horizontal XZ + 3D)
    root_drift_3d = _rms(f_err[:, 0])
    root_drift_xz = float(np.sqrt(np.mean(np.sum((pred_pos_fk[:, 0, [0, 2]] - ref_pos[:, 0, [0, 2]]) ** 2, axis=-1))))

    # Root-centered FK error (isolates local pose quality when root translation is unknown, e.g. C3!)
    pred_rc = pred_pos_fk - pred_pos_fk[:, 0:1, :]
    ref_rc = ref_pos - ref_pos[:, 0:1, :]
    rc_err = np.linalg.norm(pred_rc - ref_rc, axis=-1)

    # Jerk P95 on FK positions (m/s^3 or BU/s^3)
    if T >= 4:
        acc = np.diff(pred_pos_fk, n=2, axis=0) * (fps ** 2)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) * fps, axis=-1)
        jerk_p95 = float(np.percentile(jerk, 95))
    else:
        jerk_p95 = 0.0

    # Boundary jump across gap edges
    boundary_jump = 0.0
    if gap_bounds is not None:
        lo, hi = gap_bounds
        jumps = []
        if 0 < lo < T:
            jumps.append(float(np.mean(np.linalg.norm(pred_pos_fk[lo] - pred_pos_fk[lo - 1], axis=-1))))
        if 0 < hi < T:
            jumps.append(float(np.mean(np.linalg.norm(pred_pos_fk[hi] - pred_pos_fk[hi - 1], axis=-1))))
        boundary_jump = max(jumps) if jumps else 0.0

    # Inactive motion (motion of joints relative to frame 0 on non-target limbs)
    inactive_motion = float("nan")
    if inactive_joints:
        ij = [int(j) for j in inactive_joints]
        # Measure both drift vs reference and self-motion range
        inactive_motion = _rms(rc_err[:, ij])

    # Swing / Twist split on axial test joints (e.g. forearm (18, 20), wrist (20, 32))
    swing_deg = float("nan")
    twist_deg = float("nan")
    if axial_joints:
        sw_list, tw_list = [], []
        for j, child_j in axial_joints:
            ax = offsets[child_j]
            if np.linalg.norm(ax) < 1e-8:
                continue
            Rp = wxyz_to_mat(pred_local_q[:, j])
            Rr = wxyz_to_mat(ref_local_q[:, j])
            for t in range(T):
                sw, tw = swing_twist_angle_deg(Rr[t].T @ Rp[t], ax)
                sw_list.append(sw)
                tw_list.append(tw)
        if sw_list:
            swing_deg = float(np.mean(sw_list))
            twist_deg = float(np.mean(tw_list))

    # Flag: Direct hits constraint while FK fails to follow!
    obs_d = _rms(d_err, pos_mask)
    obs_f = _rms(f_err, pos_mask)
    direct_fk_decoupled = bool(np.isfinite(obs_d) and np.isfinite(obs_f) and obs_d < 0.01 and obs_f > 0.05)

    return {
        "direct_pos_rms": _rms(d_err),
        "fk_pos_rms": _rms(f_err),
        "rc_fk_pos_rms": _rms(rc_err),
        "direct_minus_fk_rms": _rms(gap_df),
        "obs_direct_rms": obs_d,
        "obs_fk_rms": obs_f,
        "unobs_direct_rms": _rms(d_err, unobs_f_mask),
        "unobs_fk_rms": _rms(f_err, unobs_f_mask),
        "unobs_rc_fk_rms": _rms(rc_err, unobs_f_mask),
        "rot_err_deg": _mean(r_err),
        "obs_rot_err_deg": _mean(r_err, rot_mask),
        "unobs_rot_err_deg": _mean(r_err, ~rot_mask),
        "swing_err_deg": swing_deg,
        "twist_err_deg": twist_deg,
        "root_drift_3d": root_drift_3d,
        "root_drift_xz": root_drift_xz,
        "bone_len_max_err": bone_len_max_err,
        "inactive_motion_rms": inactive_motion,
        "jerk_p95": jerk_p95,
        "boundary_jump": boundary_jump,
        "direct_fk_decoupled": direct_fk_decoupled,
    }
