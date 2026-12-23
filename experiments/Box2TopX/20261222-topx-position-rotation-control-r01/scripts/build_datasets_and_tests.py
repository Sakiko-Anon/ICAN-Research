#!/usr/bin/env python3
"""Stage 2: Build verified synthetic (S01-S10 incl. axial twist), D3 (N01-N12),
and DancingBox real Simple_Test (6 clips) datasets + run strict ZERO-LEAKAGE unit tests.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261222-topx-position-rotation-control-r01"
sys.path.insert(0, str(EXP / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"))

from box2topx_adapter import (  # noqa: E402
    fk_xbot,
    load_xbot52_rig,
    mat_to_wxyz,
    wxyz_to_mat,
)
from pos_rot_control_lib import (  # noqa: E402
    FOREARM_L,
    HAND_L,
    align_mat,
    build_decoupled_condition,
    swing_twist_angle_deg,
    unit,
)

S_SRC = ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded"
D3_SRC = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/inputs/natural_motion"
DB_EXP = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01"

S_NAMES = [
    "S01_tpose_idle",
    "S02_standing_idle",
    "S03_left_arm_raise",
    "S04_left_elbow_bend",
    "S05_left_arm_elbow_compound",
    "S06_right_leg_knee",
    "S07_tpose_dual_arms_opposite",
    "S08_root_translate_yaw",
]

LIMB_MAP = {
    "left_upper_arm": (15, 18),
    "left_forearm": (18, 20),
    "right_upper_arm": (16, 19),
    "right_forearm": (19, 21),
    "right_thigh": (2, 5),
    "right_shin": (5, 8),
    "left_thigh": (3, 6),
    "left_shin": (6, 9),
}


def build_standing_bent_elbow_base(rig: dict) -> np.ndarray:
    """Natural standing pose with left upper arm down and left elbow bent 90 deg forward (+Z)
    so forearm axial twist & wrist roll are visually unambiguous."""
    offsets = rig["tpos_offsets"]
    parents = rig["parents"]
    J = len(parents)
    Rg = np.tile(np.eye(3, dtype=np.float64)[None], (J, 1, 1))
    # Arms hanging down slightly outward
    for side, sx, arm_j, fa_j, ha_j in (
        ("Left", 1.0, 15, 18, 20),
        ("Right", -1.0, 16, 19, 21),
    ):
        d_arm = unit(np.array([sx * 0.12, -0.99, 0.02]))
        R_arm = align_mat(offsets[fa_j], d_arm)
        Rg[arm_j] = R_arm
        if side == "Left":
            # Bend left forearm straight forward (+Z) so elbow angle is ~90 deg
            d_fa = unit(np.array([0.0, 0.0, 1.0]))
            Rg[fa_j] = align_mat(offsets[ha_j], d_fa)
        else:
            Rg[fa_j] = align_mat(offsets[ha_j], d_arm)
    # Propagate global rotations to children (hands, fingers)
    over = {15, 16, 18, 19}
    for j in range(1, J):
        if j not in over and int(parents[j]) in over:
            Rg[j] = Rg[int(parents[j])]
            over.add(j)
    Rl = np.empty_like(Rg)
    Rl[0] = Rg[0]
    for j in range(1, J):
        Rl[j] = Rg[int(parents[j])].T @ Rg[j]
    return mat_to_wxyz(Rl)


def build_axial_twist_clip(rig: dict, joint_idx: int, child_idx: int, peak_deg: float = 90.0, T: int = 60):
    """Smooth 0 -> +peak_deg -> 0 pure axial twist about the parent->child bone axis!
    Zero change in `joint_idx` and `child_idx` positions (mathematically identical joint positions).
    """
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    base_q = build_standing_bent_elbow_base(rig)
    local_q = np.tile(base_q[None], (T, 1, 1))
    root_pos = np.tile(offsets[0][None], (T, 1))
    # Axis in joint's local frame (from rest child offset)
    twist_axis_local = unit(offsets[child_idx])
    phase = np.sin(np.pi * np.arange(T, dtype=np.float64) / (T - 1))  # 0 -> 1 -> 0
    angles_rad = np.radians(peak_deg * phase)
    R_base_j = wxyz_to_mat(base_q[joint_idx])
    for t in range(T):
        # Local post-multiply twist about joint's own bone axis (preserves child_idx endpoint!)
        R_tw = Rotation.from_rotvec(angles_rad[t] * twist_axis_local).as_matrix()
        local_q[t, joint_idx] = mat_to_wxyz(R_base_j @ R_tw)
    gpos = fk_xbot(root_pos, local_q, rig)
    return root_pos, local_q, gpos, angles_rad


def build_synthetic_datasets(rig: dict) -> dict:
    out_dir = EXP / "inputs/synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sname in S_NAMES:
        z = np.load(S_SRC / f"{sname}.npz", allow_pickle=True)
        gpos = z["gt_global_positions"][:60].astype(np.float64)
        lquat = z["gt_local_rotations"][:60].astype(np.float64)
        rpos = gpos[:, 0]
        # Verify FK consistency on X-Bot 52
        gpos_fk = fk_xbot(rpos, lquat, rig)
        fk_err = float(np.max(np.abs(gpos_fk - gpos)))
        np.savez(
            out_dir / f"{sname}.npz",
            global_positions=gpos,
            local_rotations=lquat,
            root_pos=rpos,
            joint_names=np.array(rig["joint_names"]),
            parents=rig["parents"],
            tpos_offsets=rig["tpos_offsets"],
            fps=np.array(30),
        )
        summary[sname] = {"frames": int(len(gpos)), "fk_check_max_err": fk_err, "type": "reused_synthetic"}

    # S09: Left ForeArm axial twist (pronation/supination: Hand center invariant!)
    rpos9, lq9, gp9, ang9 = build_axial_twist_clip(rig, FOREARM_L, HAND_L, peak_deg=90.0, T=60)
    disp_elbow9 = float(np.max(np.linalg.norm(gp9[:, FOREARM_L] - gp9[0:1, FOREARM_L], axis=-1)))
    disp_hand9 = float(np.max(np.linalg.norm(gp9[:, HAND_L] - gp9[0:1, HAND_L], axis=-1)))
    # Check swing-twist decomposition at peak frame
    peak_t = int(np.argmax(ang9))
    R0 = wxyz_to_mat(lq9[0, FOREARM_L])
    Rp = wxyz_to_mat(lq9[peak_t, FOREARM_L])
    sw9, tw9 = swing_twist_angle_deg(R0.T @ Rp, rig["tpos_offsets"][HAND_L])
    assert disp_elbow9 < 1e-12 and disp_hand9 < 1e-12, f"S09 pos changed! {disp_elbow9}, {disp_hand9}"
    assert sw9 < 1e-9 and abs(tw9 - 90.0) < 0.2, f"S09 swing/twist bad: {sw9}, {tw9}"
    np.savez(
        out_dir / "S09_forearm_axial_twist.npz",
        global_positions=gp9,
        local_rotations=lq9,
        root_pos=rpos9,
        twist_angles_deg=np.degrees(ang9),
        axial_joint=np.array(FOREARM_L),
        axial_child=np.array(HAND_L),
        joint_names=np.array(rig["joint_names"]),
        parents=rig["parents"],
        tpos_offsets=rig["tpos_offsets"],
        fps=np.array(30),
    )
    summary["S09_forearm_axial_twist"] = {
        "frames": 60,
        "type": "new_axial_unidentifiable",
        "elbow_max_pos_disp_bu": disp_elbow9,
        "hand_max_pos_disp_bu": disp_hand9,
        "peak_swing_deg": round(sw9, 6),
        "peak_twist_deg": round(tw9, 4),
    }

    # S10: Left Hand / Wrist axial roll (around Hand->Middle1 rest axis!)
    # Use LeftHandMiddle1 (32) or x-axis if middle is collinear
    MID1_L = 32
    # Actually construct wrist roll about the exact forearm bone axis (+X in rest)
    # Wait: offsets[32] has slight Y/Z angle; twist about exact wrist-roll axis = unit(offsets[HAND_L])
    # so wrist/elbow/hand centers stay strictly invariant!
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    base_q = build_standing_bent_elbow_base(rig)
    lq10 = np.tile(base_q[None], (60, 1, 1))
    rpos10 = np.tile(offsets[0][None], (60, 1))
    wrist_axis = unit(offsets[HAND_L])  # exact forearm longitudinal axis!
    phase = np.sin(np.pi * np.arange(60, dtype=np.float64) / 59.0)
    ang10 = np.radians(90.0 * phase)
    R_base_h = wxyz_to_mat(base_q[HAND_L])
    for t in range(60):
        R_tw = Rotation.from_rotvec(ang10[t] * wrist_axis).as_matrix()
        lq10[t, HAND_L] = mat_to_wxyz(R_base_h @ R_tw)
    gp10 = fk_xbot(rpos10, lq10, rig)
    disp_elbow10 = float(np.max(np.linalg.norm(gp10[:, FOREARM_L] - gp10[0:1, FOREARM_L], axis=-1)))
    disp_hand10 = float(np.max(np.linalg.norm(gp10[:, HAND_L] - gp10[0:1, HAND_L], axis=-1)))
    # Check distal finger moved (so rotation is visually real!)
    disp_thumb10 = float(np.max(np.linalg.norm(gp10[:, 22] - gp10[0:1, 22], axis=-1)))
    pt10 = int(np.argmax(ang10))
    sw10, tw10 = swing_twist_angle_deg(wxyz_to_mat(lq10[0, HAND_L]).T @ wxyz_to_mat(lq10[pt10, HAND_L]), wrist_axis)
    assert disp_elbow10 < 1e-12 and disp_hand10 < 1e-12, f"S10 pos changed! {disp_elbow10}, {disp_hand10}"
    assert sw10 < 1e-9 and abs(tw10 - 90.0) < 0.2
    np.savez(
        out_dir / "S10_wrist_roll.npz",
        global_positions=gp10,
        local_rotations=lq10,
        root_pos=rpos10,
        twist_angles_deg=np.degrees(ang10),
        axial_joint=np.array(HAND_L),
        axial_child=np.array(MID1_L),
        twist_axis_local=wrist_axis,
        joint_names=np.array(rig["joint_names"]),
        parents=rig["parents"],
        tpos_offsets=rig["tpos_offsets"],
        fps=np.array(30),
    )
    summary["S10_wrist_roll"] = {
        "frames": 60,
        "type": "new_axial_unidentifiable",
        "elbow_max_pos_disp_bu": disp_elbow10,
        "hand_max_pos_disp_bu": disp_hand10,
        "thumb_max_pos_disp_bu": round(disp_thumb10, 5),
        "peak_swing_deg": round(sw10, 6),
        "peak_twist_deg": round(tw10, 4),
    }
    return summary


def build_d3_manifest(rig: dict) -> dict:
    out_dir = EXP / "inputs/d3"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_src = json.loads((D3_SRC / "manifest.json").read_text(encoding="utf-8"))
    summary = {}
    for key, info in m_src.items():
        z = np.load(D3_SRC / f"{key}.npz", allow_pickle=True)
        gpos = z["global_positions"][:60].astype(np.float64)
        lquat = z["local_rotations"][:60].astype(np.float64)
        rpos = gpos[:, 0]
        gpos_fk = fk_xbot(rpos, lquat, rig)
        fk_err = float(np.max(np.abs(gpos_fk - gpos)))
        np.savez(
            out_dir / f"{key}.npz",
            global_positions=gpos,
            local_rotations=lquat,
            root_pos=rpos,
            joint_names=np.array(rig["joint_names"]),
            parents=rig["parents"],
            tpos_offsets=rig["tpos_offsets"],
            fps=np.array(30),
        )
        summary[key] = {
            "split": info["split"],
            "category": info["category"],
            "prompt": info["prompt"],
            "source_note": "digital_reference_not_optical_mocap_gt",
            "fk_check_max_err": fk_err,
        }
    return summary


def build_dancingbox_inputs(rig: dict) -> dict:
    """Build real Simple_Test DancingBox observation packs strictly on win60 @ 30 FPS.
    Explicitly separates:
      - `segment_centers_yup`: raw BBox midpoints (NOT joint centers!)
      - `segment_axes_yup`: unit PCA major axes oriented proximal -> distal
      - `derived_joint_positions`: X-Bot retargeted joint endpoints computed strictly from BBox directions
      - `valid_30_per_part`: observed vs interpolated flags resampled to 30 FPS
      - `m5_proxy_*`: M5 Direct IK proxy reference (explicitly NOT ground truth!)
    """
    cfg = json.loads((DB_EXP / "config/experiment_config.json").read_text(encoding="utf-8"))
    out_dir = EXP / "inputs/dancingbox"
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = rig["tpos_offsets"]
    parents = rig["parents"]
    rest_gpos = np.zeros((52, 3), dtype=np.float64)
    for j in range(52):
        p = int(parents[j])
        rest_gpos[j] = offsets[j] if p < 0 else rest_gpos[p] + offsets[j]

    summary = {}
    for clip, vcfg in cfg["videos"].items():
        win_lo, win_hi = vcfg["unimate_window"]
        T = 60
        init_pose = vcfg["init_pose"]
        bdir = DB_EXP / "mocap" / clip / "bbox_split"
        pi3_dir = DB_EXP / "mocap" / clip / "pi3_work"
        m5_p = DB_EXP / "animations" / clip / "M5_direct_ik_win60/motion.npz"

        msum = json.loads((bdir / "mocap_summary.json").read_text(encoding="utf-8"))
        fm = json.loads((pi3_dir / "frame_mapping.json").read_text(encoding="utf-8"))
        labels = list(msum["labels"])
        axes_m = np.load(bdir / "segment_axes_clean.npy").astype(np.float64)       # (N_m, K, 3)
        centers_m = np.load(bdir / "segment_centers_clean.npy").astype(np.float64) # (N_m, K, 3)
        valid_m = np.load(bdir / "valid_mask.npy").astype(bool)                    # (N_m, K)
        src_idx = np.asarray(fm["source_indices"], dtype=np.float64)
        n_m = len(src_idx)
        K = len(labels)

        # Resample segment axes, centers, and validity flags onto exact win60 [win_lo, win_hi)
        dst_t = np.arange(win_lo, win_hi, dtype=np.float64)
        axes_60 = np.zeros((T, K, 3), dtype=np.float64)
        centers_60 = np.zeros((T, K, 3), dtype=np.float64)
        valid_60 = np.zeros((T, K), dtype=bool)
        is_exact_sample = np.zeros(T, dtype=bool)
        for ti, tf in enumerate(dst_t):
            lo_i = max(0, min(int(np.searchsorted(src_idx, tf, side="right") - 1), n_m - 1))
            hi_i = min(lo_i + 1, n_m - 1)
            exact = abs(src_idx[lo_i] - tf) < 1e-6
            is_exact_sample[ti] = exact
            w = 0.0 if (exact or hi_i == lo_i) else float((tf - src_idx[lo_i]) / (src_idx[hi_i] - src_idx[lo_i]))
            for k in range(K):
                ax = (1.0 - w) * axes_m[lo_i, k] + w * axes_m[hi_i, k]
                axes_60[ti, k] = unit(ax)
                centers_60[ti, k] = (1.0 - w) * centers_m[lo_i, k] + w * centers_m[hi_i, k]
                valid_60[ti, k] = bool(valid_m[lo_i, k] and (exact or valid_m[hi_i, k]))

        # Compute scale factor from torso/upper-limb segment length in Pi3 units -> X-Bot BU
        # strictly for measuring the naive BBox-center vs joint-center offset!
        bbox_clean = np.load(bdir / "bboxs_clean.npy").astype(np.float64)  # (N_m, K, 8, 3)
        torso_i = labels.index("torso")
        torso_ext_med = float(np.median([np.linalg.norm(bbox_clean[i, torso_i].max(0) - bbox_clean[i, torso_i].min(0)) for i in range(n_m)]))
        # Approximate X-Bot torso height (Spine2 - Hips)
        xbot_torso_len = float(np.linalg.norm(rest_gpos[7] - rest_gpos[0]))
        # Use upper limb major extent if available for cleaner anatomical scale
        scale_pi3_to_bu = xbot_torso_len / max(torso_ext_med, 1e-6)
        # Re-center naive BBox centers onto X-Bot Hips using frame-0 torso center
        naive_centers_bu = (centers_60 - centers_60[0:1, torso_i:torso_i + 1]) * scale_pi3_to_bu + rest_gpos[0][None, None]

        # Build base pose (standing arms down OR T-pose) for unobserved non-tracked joints
        base_q = np.zeros((52, 4), dtype=np.float64)
        base_q[:, 0] = 1.0
        if init_pose == "standing":
            Rg = np.tile(np.eye(3)[None], (52, 1, 1))
            for sx, aj, fj, hj in ((1.0, 15, 18, 20), (-1.0, 16, 19, 21)):
                d = unit(np.array([sx * 0.10, -0.99, 0.02]))
                Rg[aj] = align_mat(offsets[fj], d)
                Rg[fj] = align_mat(offsets[hj], d)
            for j in range(1, 52):
                p = int(parents[j])
                if j not in (15, 16, 18, 19) and p in (15, 16, 18, 19, 20, 21):
                    Rg[j] = Rg[p]
            Rl = np.empty_like(Rg)
            Rl[0] = Rg[0]
            for j in range(1, 52):
                Rl[j] = Rg[int(parents[j])].T @ Rg[j]
            base_q = mat_to_wxyz(Rl)

        # Compute derived X-Bot joint positions STRICTLY from observed BBox limb axes & X-Bot bone lengths
        # (starting from rest shoulder/hip anchors + L_u * dir_u + L_l * dir_l!)
        # Note: DOES NOT use M5 rotations!
        derived_pos = np.tile(fk_xbot(rest_gpos[0:1], base_q[None], rig), (T, 1, 1))
        derived_pos_mask = np.zeros((T, 52), dtype=bool)
        derived_pos_mask[:, 0] = True  # root anchored at X-Bot standing height
        dir_bone_list = []
        for k, lname in enumerate(labels):
            if lname in LIMB_MAP:
                p_j, c_j = LIMB_MAP[lname]
                dir_bone_list.append((k, p_j, c_j))
        # Order proximal -> distal
        dir_bone_list.sort(key=lambda x: x[1])
        for t in range(T):
            for k, p_j, c_j in dir_bone_list:
                if valid_60[t, k]:
                    bl = float(np.linalg.norm(offsets[c_j]))
                    derived_pos[t, c_j] = derived_pos[t, p_j] + bl * axes_60[t, k]
                    derived_pos_mask[t, p_j] = True
                    derived_pos_mask[t, c_j] = True

        # Measure naive BBox center vs derived joint center offset (proves why BBox center != joint center!)
        naive_vs_derived = {}
        for k, p_j, c_j in dir_bone_list:
            mid_true = 0.5 * (derived_pos[:, p_j] + derived_pos[:, c_j])
            off_joint = float(np.mean(np.linalg.norm(naive_centers_bu[:, k] - derived_pos[:, p_j], axis=-1)))
            off_mid = float(np.mean(np.linalg.norm(naive_centers_bu[:, k] - mid_true, axis=-1)))
            naive_vs_derived[labels[k]] = {
                "dist_to_prox_joint_bu": round(off_joint, 4),
                "dist_to_segment_mid_bu": round(off_mid, 4),
            }

        # Load M5 Direct IK proxy reference (win60)
        zm5 = np.load(m5_p, allow_pickle=True)
        m5_pos = zm5["global_positions"][:60].astype(np.float64)
        m5_quat = zm5["local_rotations"][:60].astype(np.float64)

        np.savez(
            out_dir / f"{clip}.npz",
            labels=np.array(labels),
            init_pose=np.array(init_pose),
            win_lo=np.array(win_lo),
            win_hi=np.array(win_hi),
            axes_60=axes_60,
            centers_60_pi3=centers_60,
            naive_centers_bu=naive_centers_bu,
            valid_60=valid_60,
            is_exact_sample=is_exact_sample,
            base_local_q=base_q,
            derived_pos=derived_pos,
            derived_pos_mask=derived_pos_mask,
            m5_proxy_pos=m5_pos,
            m5_proxy_quat=m5_quat,
            scale_pi3_to_bu=np.array(scale_pi3_to_bu),
            joint_names=np.array(rig["joint_names"]),
            parents=rig["parents"],
            tpos_offsets=rig["tpos_offsets"],
            fps=np.array(30),
        )
        summary[clip] = {
            "init_pose": init_pose,
            "win60": [int(win_lo), int(win_hi)],
            "labels": labels,
            "primary_limb": vcfg["primary_limb"],
            "valid_frac_win60": float(valid_60.mean()),
            "exact_mocap_frames_in_win60": int(is_exact_sample.sum()),
            "scale_pi3_to_bu": round(scale_pi3_to_bu, 4),
            "bbox_center_offset_bu": naive_vs_derived,
            "reference_note": "M5_direct_ik_win60_is_proxy_NOT_ground_truth",
        }
    return summary


def run_zero_leakage_unit_tests(rig: dict) -> dict:
    """Strictly verify zero hidden-frame & zero GT-rotation leakage across all modes!"""
    z = np.load(EXP / "inputs/d3/N01_walk.npz")
    gp = z["global_positions"][:60].astype(np.float64)
    lq = z["local_rotations"][:60].astype(np.float64)

    # Create brutally corrupted copies
    obs_f = [0, 8, 16, 24, 32, 40, 48, 56, 59]
    hidden_f = [t for t in range(60) if t not in obs_f]

    # Random orthogonal quaternions on ALL frames/joints
    rng = np.random.default_rng(12345)
    lq_corrupt = mat_to_wxyz(Rotation.random(60 * 52, random_state=rng).as_matrix().reshape(60, 52, 3, 3))
    # Corrupted positions on hidden frames ONLY (and HUGE noise on unobserved joints)
    gp_corrupt_hidden = gp.copy()
    gp_corrupt_hidden[hidden_f] += 100.0
    gp_corrupt_all = gp + 100.0

    results = {}
    # Test 1: C2, C4, C5, C6 MUST be bitwise identical when ALL GT rotations are corrupted!
    for cid in ("C2", "C4", "C5", "C6"):
        c_clean = build_decoupled_condition(cond_id=cid, obs_frames=obs_f, gt_global_pos=gp, gt_local_quat=lq, rig=rig, seed=42)
        c_bad_r = build_decoupled_condition(cond_id=cid, obs_frames=obs_f, gt_global_pos=gp, gt_local_quat=lq_corrupt, rig=rig, seed=42)
        d_cond = float(np.max(np.abs(c_clean["cond_norm"] - c_bad_r["cond_norm"])))
        d_init = float(np.max(np.abs(c_clean["init_norm_pchip"] - c_bad_r["init_norm_pchip"])))
        # Test 2: hidden frames corrupted -> bitwise identical!
        c_bad_h = build_decoupled_condition(cond_id=cid, obs_frames=obs_f, gt_global_pos=gp_corrupt_hidden, gt_local_quat=lq_corrupt, rig=rig, seed=42)
        d_hid = float(np.max(np.abs(c_clean["cond_norm"] - c_bad_h["cond_norm"])))
        d_hid_init = float(np.max(np.abs(c_clean["init_norm_pchip"] - c_bad_h["init_norm_pchip"])))
        # Verify velocity/contact channels 9:13 NEVER locked in C2-C6
        vel_locked = int(c_clean["cond_mask"][:, :, 9:13].sum())
        assert d_cond == 0.0 and d_init == 0.0 and d_hid == 0.0 and d_hid_init == 0.0 and vel_locked == 0, (
            f"LEAKAGE DETECTED in {cid}: d_cond={d_cond}, d_init={d_init}, d_hid={d_hid}, vel_locked={vel_locked}"
        )
        results[cid] = {
            "gt_rot_leak_max_diff": d_cond,
            "gt_rot_init_leak_max_diff": d_init,
            "hidden_frame_leak_max_diff": d_hid,
            "vel_contact_locked_cells": vel_locked,
            "pass": True,
        }

    # Test 3: C3 (rot only) MUST be bitwise identical when ALL GT positions are corrupted!
    c3_clean = build_decoupled_condition(cond_id="C3", obs_frames=obs_f, gt_global_pos=gp, gt_local_quat=lq, rig=rig, seed=42)
    c3_bad_p = build_decoupled_condition(cond_id="C3", obs_frames=obs_f, gt_global_pos=gp_corrupt_all, gt_local_quat=lq, rig=rig, seed=42)
    d3_cond = float(np.max(np.abs(c3_clean["cond_norm"] - c3_bad_p["cond_norm"])))
    d3_init = float(np.max(np.abs(c3_clean["init_norm_pchip"] - c3_bad_p["init_norm_pchip"])))
    assert d3_cond == 0.0 and d3_init == 0.0 and int(c3_clean["cond_mask"][:, :, 0:3].sum()) == 0
    results["C3"] = {
        "gt_pos_leak_max_diff": d3_cond,
        "gt_pos_init_leak_max_diff": d3_init,
        "pos_channels_locked_cells": int(c3_clean["cond_mask"][:, :, 0:3].sum()),
        "vel_contact_locked_cells": int(c3_clean["cond_mask"][:, :, 9:13].sum()),
        "pass": True,
    }

    # Test 4: C1 sparse MUST NOT lock 9:13 on isolated keyframes!
    c1_sp = build_decoupled_condition(cond_id="C1", obs_frames=obs_f, gt_global_pos=gp, gt_local_quat=lq, rig=rig, seed=42)
    c1_sp_bad_h = build_decoupled_condition(cond_id="C1", obs_frames=obs_f, gt_global_pos=gp_corrupt_hidden, gt_local_quat=lq, rig=rig, seed=42)
    d1_hid = float(np.max(np.abs(c1_sp["cond_norm"] - c1_sp_bad_h["cond_norm"])))
    vel_sp = int(c1_sp["cond_mask"][:, :, 9:13].sum())
    assert d1_hid == 0.0 and vel_sp == 0
    results["C1_sparse"] = {
        "hidden_frame_leak_max_diff": d1_hid,
        "vel_contact_locked_cells": vel_sp,
        "pass": True,
    }
    return results


def main():
    rig, _, _ = load_xbot52_rig()
    syn = build_synthetic_datasets(rig)
    d3 = build_d3_manifest(rig)
    db = build_dancingbox_inputs(rig)
    tests = run_zero_leakage_unit_tests(rig)
    meta = {
        "synthetic": syn,
        "d3": d3,
        "dancingbox": db,
        "zero_leakage_unit_tests": tests,
    }
    out_p = EXP / "inputs/dataset_summary.json"
    out_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Stage 2] Built S01-S10, N01-N12, Simple_Test 6 clips.")
    print("[Stage 2] S09:", json.dumps(syn["S09_forearm_axial_twist"]))
    print("[Stage 2] S10:", json.dumps(syn["S10_wrist_roll"]))
    print("[Stage 2] ZERO-LEAKAGE TESTS ALL PASSED:", list(tests.keys()))
    print(f"[Stage 2] Saved -> {out_p}")


if __name__ == "__main__":
    main()
