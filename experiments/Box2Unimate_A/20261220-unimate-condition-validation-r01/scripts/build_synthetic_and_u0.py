#!/usr/bin/env python3
"""Stage 2 + Stage 3 (U0): Build 8 synthetic X-Bot 52-joint GT motions & run encode-decode round-trip.

Each synthetic clip has 61 poses -> exactly 60 UniMate feature frames (30 FPS, 2.00 s).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01")
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")
STATS_NPY = UNI / "outputs/unimate_uniml3d_f60_v3/dataset_stats.npy"

sys.path.insert(0, str(UNI))
from Animation import Animation, positions_global
from Quaternions import Quaternions
from data_process.utils.skeleton import get_root_facing_quat
from unimate.dataset.transforms import apply_normalization
from unimate.utils.motion_utils import (
    compute_rots_from_tpos,
    compute_unimate_motion_feats,
    recover_unimate_anim_from_rot,
    recover_unimate_joint_pos_from_ric,
    recover_unimate_joint_pos_from_rot,
)


def ease(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(np.linalg.norm(v), 1e-12)


def align_mat(a, b):
    a, b = unit(a), unit(b)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1.0 - 1e-10:
        return np.eye(3)
    if d < -1.0 + 1e-10:
        ax = unit(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]))
        return Rotation.from_rotvec(np.pi * ax).as_matrix()
    q = np.r_[np.cross(a, b), 1.0 + d]
    return Rotation.from_quat(q).as_matrix()


def rot_to_wxyz(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def fk_52(local_wxyz, root_pos, offsets, parents):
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
    return gpos, grot


def rot_angle_deg(q1_wxyz, q2_wxyz) -> np.ndarray:
    shape = q1_wxyz.shape[:-1]
    r1 = Rotation.from_quat(np.asarray(q1_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    r2 = Rotation.from_quat(np.asarray(q2_wxyz)[..., [1, 2, 3, 0]].reshape(-1, 4))
    return np.degrees((r1.inv() * r2).magnitude()).reshape(shape)


def make_standing_base(names, rest):
    """Exact local rotations for standing arms-down pose (NOT T-pose!)."""
    q = np.zeros((52, 4), dtype=np.float64)
    q[:, 0] = 1.0
    for side, sx in (("Left", +1.0), ("Right", -1.0)):
        arm = names.index(f"mixamorig:{side}Arm")
        farm = names.index(f"mixamorig:{side}ForeArm")
        hand = names.index(f"mixamorig:{side}Hand")
        d = unit([sx * 0.10, -0.99, 0.02])
        Ru = align_mat(rest[farm] - rest[arm], d)
        Rl = align_mat(rest[hand] - rest[farm], d)
        q[arm] = rot_to_wxyz(Ru)
        q[farm] = rot_to_wxyz(Ru.T @ Rl)
    return q


def build_synthetic(sid, names, parents, offsets, rest, T=61):
    s = np.linspace(0.0, 1.0, T)
    e = ease(s)
    local = np.zeros((T, 52, 4), dtype=np.float64)
    local[:, :, 0] = 1.0
    root_pos = np.tile(rest[0][None], (T, 1))

    j = lambda n: names.index(f"mixamorig:{n}")
    st = make_standing_base(names, rest)

    if sid == "S01_tpose_idle":
        prompt = "a person stands still in a T-pose with both arms outstretched"
        chain = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                 "RightShoulder", "RightArm", "RightForeArm", "RightHand"]
        limb = "both_arms"
    elif sid == "S02_standing_idle":
        prompt = "a person stands still in place with both arms hanging down at their sides"
        local[:] = st[None]
        chain = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
        limb = "left_arm"
    elif sid == "S03_left_arm_raise":
        prompt = "a person standing still raises their left arm out to the side"
        local[:] = st[None]
        for t in range(T):
            ang = np.deg2rad(6.0 + 69.0 * e[t])
            d = unit([np.sin(ang), -np.cos(ang), 0.02])
            Ru = align_mat(rest[j("LeftForeArm")] - rest[j("LeftArm")], d)
            Rl = align_mat(rest[j("LeftHand")] - rest[j("LeftForeArm")], d)
            local[t, j("LeftArm")] = rot_to_wxyz(Ru)
            local[t, j("LeftForeArm")] = rot_to_wxyz(Ru.T @ Rl)
        chain = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
        limb = "left_arm"
    elif sid == "S04_left_elbow_bend":
        prompt = "a person standing still bends their left elbow so the forearm points out to the left"
        local[:] = st[None]
        d_up = unit([0.10, -0.99, 0.02])
        Ru = align_mat(rest[j("LeftForeArm")] - rest[j("LeftArm")], d_up)
        for t in range(T):
            ang = np.deg2rad(6.0 + 84.0 * e[t])
            d_lo = unit([np.sin(ang), -np.cos(ang), 0.02])
            Rl = align_mat(rest[j("LeftHand")] - rest[j("LeftForeArm")], d_lo)
            local[t, j("LeftArm")] = rot_to_wxyz(Ru)
            local[t, j("LeftForeArm")] = rot_to_wxyz(Ru.T @ Rl)
        chain = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
        limb = "left_arm"
    elif sid == "S05_left_arm_elbow_compound":
        prompt = "a person standing still raises their left arm out to the side while bending the left elbow"
        local[:] = st[None]
        for t in range(T):
            a_up = np.deg2rad(6.0 + 59.0 * e[t])
            a_lo = np.deg2rad(6.0 + 115.0 * e[t])
            Ru = align_mat(rest[j("LeftForeArm")] - rest[j("LeftArm")], unit([np.sin(a_up), -np.cos(a_up), 0.02]))
            Rl = align_mat(rest[j("LeftHand")] - rest[j("LeftForeArm")], unit([np.sin(a_lo), -np.cos(a_lo), 0.12]))
            local[t, j("LeftArm")] = rot_to_wxyz(Ru)
            local[t, j("LeftForeArm")] = rot_to_wxyz(Ru.T @ Rl)
        chain = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
        limb = "left_arm"
    elif sid == "S06_right_leg_knee":
        prompt = "a person standing on their left leg raises their right leg forward and bends the right knee"
        local[:] = st[None]
        for t in range(T):
            a_hi = np.deg2rad(75.0 * e[t])
            a_kn = np.deg2rad(85.0 * e[t])
            d_th = unit([0.0, -np.cos(a_hi), np.sin(a_hi)])
            d_sh = unit([0.0, -np.cos(a_hi - a_kn), np.sin(a_hi - a_kn)])
            Ru = align_mat(rest[j("RightLeg")] - rest[j("RightUpLeg")], d_th)
            Rl = align_mat(rest[j("RightFoot")] - rest[j("RightLeg")], d_sh)
            local[t, j("RightUpLeg")] = rot_to_wxyz(Ru)
            local[t, j("RightLeg")] = rot_to_wxyz(Ru.T @ Rl)
        chain = ["Hips", "RightUpLeg", "RightLeg", "RightFoot"]
        limb = "right_leg"
    elif sid == "S07_tpose_dual_arms_opposite":
        prompt = "a person standing with arms outstretched raises their right arm up while lowering their left arm down"
        for t in range(T):
            a_l = np.deg2rad(-70.0 * e[t])  # lowers from horizontal (+X) down (-Y)
            a_r = np.deg2rad(+60.0 * e[t])  # raises from horizontal (-X) up (+Y)
            dl = unit([np.cos(a_l), np.sin(a_l), 0.0])
            dr = unit([-np.cos(a_r), np.sin(a_r), 0.0])
            Rlu = align_mat(rest[j("LeftForeArm")] - rest[j("LeftArm")], dl)
            Rll = align_mat(rest[j("LeftHand")] - rest[j("LeftForeArm")], dl)
            Rru = align_mat(rest[j("RightForeArm")] - rest[j("RightArm")], dr)
            Rrl = align_mat(rest[j("RightHand")] - rest[j("RightForeArm")], dr)
            local[t, j("LeftArm")] = rot_to_wxyz(Rlu)
            local[t, j("LeftForeArm")] = rot_to_wxyz(Rlu.T @ Rll)
            local[t, j("RightArm")] = rot_to_wxyz(Rru)
            local[t, j("RightForeArm")] = rot_to_wxyz(Rru.T @ Rrl)
        chain = ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                 "RightShoulder", "RightArm", "RightForeArm", "RightHand"]
        limb = "both_arms"
    elif sid == "S08_root_translate_yaw":
        prompt = "a person walks forward slightly while turning to the left"
        local[:] = st[None]
        for t in range(T):
            yaw = np.deg2rad(45.0 * e[t])
            local[t, 0] = Rotation.from_euler("y", yaw).as_quat()[[3, 0, 1, 2]]
            root_pos[t] = rest[0] + np.array([0.25 * e[t], 0.0, 0.60 * e[t]])
        chain = ["Hips", "Spine", "RightUpLeg", "LeftUpLeg"]
        limb = "root"
    else:
        raise ValueError(sid)

    gpos, _ = fk_52(local, root_pos, offsets, parents)
    return local, root_pos, gpos, prompt, chain, limb


def main():
    rig = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    rest = np.asarray(rig["tpos_first_frame"], dtype=np.float64)
    bone_lens = np.linalg.norm(offsets[1:], axis=-1)

    stats = np.load(STATS_NPY, allow_pickle=True).item()["mixamo"]
    mean = np.tile(stats["mean_local"], (52, 1))
    mean[0] = stats["mean_root"]
    std = np.tile(stats["std_local"], (52, 1))
    std[0] = stats["std_root"]

    face = [names.index("mixamorig:RightUpLeg"), names.index("mixamorig:LeftUpLeg")]
    sids = [
        "S01_tpose_idle",
        "S02_standing_idle",
        "S03_left_arm_raise",
        "S04_left_elbow_bend",
        "S05_left_arm_elbow_compound",
        "S06_right_leg_knee",
        "S07_tpose_dual_arms_opposite",
        "S08_root_translate_yaw",
    ]

    u0_report = {}
    meta_all = {}
    for sid in sids:
        local, root_pos, gpos, prompt, chain, limb = build_synthetic(sid, names, parents, offsets, rest, T=61)
        # Save synthetic GT
        sdir = EXP / "inputs/synthetic" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            sdir / "gt_motion.npz",
            global_positions=gpos,
            local_rotations=local,
            root_pos=root_pos,
            joint_names=np.asarray(names),
            parents=parents,
            tpos_offsets=offsets,
            fps=30,
        )

        # Encode to UniMate (60, 52, 12) features
        coord = np.broadcast_to(offsets, (61, 52, 3)).copy()
        coord[:, 0] = root_pos
        anim = Animation(
            rotations=Quaternions(local),
            positions=coord,
            offsets=offsets,
            parents=parents,
            orients=Quaternions.id(0),
        )
        facing = get_root_facing_quat(gpos, face, body_axis=False)
        tpos_id = Quaternions(np.broadcast_to([1.0, 0.0, 0.0, 0.0], local.shape).copy())
        rebased = compute_rots_from_tpos(tpos_id, anim.rotations, parents)
        feats = np.asarray(compute_unimate_motion_feats(gpos, rebased, parents, facing), dtype=np.float64)
        assert feats.shape == (60, 52, 12) and np.isfinite(feats).all()

        # Normalize -> Denormalize (exact pipeline!)
        norm = apply_normalization(feats, mean, std)
        # Note: std==0 channels become 0 during norm -> restore mean during denorm!
        denorm = norm * std[None] + mean[None]

        # Decode via official functions:
        # 1) recover_unimate_joint_pos_from_ric (RIC)
        ric_pos = recover_unimate_joint_pos_from_ric(denorm)  # (60, 52, 3)
        # 2) recover_unimate_joint_pos_from_rot (FK, orients=id)
        fk_pos_id = recover_unimate_joint_pos_from_rot(denorm, parents, offsets)  # (60, 52, 3)
        # 3) recover_unimate_anim_from_rot (orients=r_rot_quat!)
        rec_anim = recover_unimate_anim_from_rot(denorm, parents, offsets)
        fk_pos_anim = positions_global(rec_anim)
        rec_local = rec_anim.rotations.qs

        # Compare frames [0..59] against original GT [0..59]
        gt60 = gpos[:60]
        ric_rms = float(np.sqrt(np.mean(np.sum((ric_pos - gt60) ** 2, axis=-1))))
        fk_id_rms = float(np.sqrt(np.mean(np.sum((fk_pos_id - gt60) ** 2, axis=-1))))
        fk_anim_rms = float(np.sqrt(np.mean(np.sum((fk_pos_anim - gt60) ** 2, axis=-1))))
        ric_fk_gap = float(np.sqrt(np.mean(np.sum((ric_pos - fk_pos_id) ** 2, axis=-1))))
        # Check leaf joints excluded for rotation comparison (leaves have identity in HML)
        has_child = np.isin(np.arange(52), parents[1:])
        rot_err_all = rot_angle_deg(rec_local, local[:60])
        rot_err_nonleaf_max = float(rot_err_all[:, has_child].max())
        rot_err_nonleaf_mean = float(rot_err_all[:, has_child].mean())
        root_pos_err = float(np.linalg.norm(fk_pos_id[:, 0] - gt60[:, 0], axis=-1).max())
        bone_err = float(np.max(np.abs(np.linalg.norm(fk_pos_id[:, 1:] - fk_pos_id[:, parents[1:]], axis=-1) - bone_lens)))
        # Also test non-zero-std feature diff
        nz_std = np.broadcast_to((std > 0)[None], feats.shape)
        feat_denorm_err = float(np.max(np.abs(denorm[nz_std] - feats[nz_std]))) if np.any(nz_std) else 0.0
        zero_std_max_err = float(np.max(np.abs(denorm[~nz_std] - feats[~nz_std]))) if np.any(~nz_std) else 0.0
        n_zero_std = int(np.sum(std == 0))
        min_std_val = float(np.min(std))

        # Save encoded features & U0 outputs
        np.savez_compressed(
            EXP / "features/encoded" / f"{sid}.npz",
            features=feats.astype(np.float32),
            normalized=norm.astype(np.float32),
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
            joint_names=np.asarray(names),
            parents=parents,
            tpos_offsets=offsets,
            gt_global_positions=gt60,
            gt_local_rotations=local[:60],
        )
        u0_dir = EXP / "runs/U0_roundtrip" / sid
        u0_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            u0_dir / "motion.npz",
            global_positions=fk_pos_id,
            global_positions_anim_orients=fk_pos_anim,
            ric_positions=ric_pos,
            local_rotations=rec_local,
            joint_names=np.asarray(names),
            parents=parents,
            tpos_offsets=offsets,
            fps=30,
        )

        rec = {
            "ric_rms_bu": round(ric_rms, 8),
            "fk_rms_orients_id_bu": round(fk_id_rms, 8),
            "fk_rms_anim_orients_bu": round(fk_anim_rms, 8),
            "ric_fk_gap_bu": round(ric_fk_gap, 8),
            "rot_nonleaf_max_deg": round(rot_err_nonleaf_max, 6),
            "rot_nonleaf_mean_deg": round(rot_err_nonleaf_mean, 6),
            "root_pos_max_err_bu": round(root_pos_err, 8),
            "bone_len_max_err_bu": round(bone_err, 8),
            "feat_nz_std_max_err": round(feat_denorm_err, 10),
            "feat_zero_std_max_err": round(zero_std_max_err, 10),
            "n_zero_std": n_zero_std,
            "min_std_val": min_std_val,
            "pass_pos_1e4": fk_id_rms < 1e-4,
            "pass_rot_01deg": rot_err_nonleaf_max < 0.1,
            "pass_anim_orients": fk_anim_rms < 1e-4,
        }
        u0_report[sid] = rec
        meta_all[sid] = {"prompt": prompt, "chain": chain, "limb": limb, "n_poses": 61, "n_features": 60}
        print(f"[U0] {sid:28s}: fk_id={fk_id_rms:.2e} fk_anim={fk_anim_rms:.2e} ric={ric_rms:.2e} rot_max={rot_err_nonleaf_max:.4f}deg zero_std_err={zero_std_max_err:.4f} PASS={rec['pass_pos_1e4'] and rec['pass_rot_01deg']}")

    (EXP / "inputs/synthetic/manifest.json").write_text(json.dumps(meta_all, indent=2), encoding="utf-8")
    (EXP / "metrics/U0_roundtrip.json").write_text(json.dumps(u0_report, indent=2), encoding="utf-8")
    print("Saved U0 report to metrics/U0_roundtrip.json")


if __name__ == "__main__":
    main()
