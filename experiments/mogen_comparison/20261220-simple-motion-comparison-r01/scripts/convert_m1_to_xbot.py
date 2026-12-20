#!/usr/bin/env python3
"""Convert DancingBox M1 HumanML3D 22-joint positions (20 Hz) -> X-Bot 52-joint motion.npz (30 FPS).

Preserves exact X-Bot T-pose rest pose, bone lengths, and duration (no speed warping!).
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
RIG_COND = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261210-video01-mogen-comparison-r01\box2unimate_a\rig52\cond.npy")

# HumanML3D (parent_idx, child_idx) -> X-Bot joint name whose bone direction aligns to child-parent
BONE_MAP = [
    (0,  3,  "mixamorig:Hips"),         # Wait: Hips oriented from spine+hip lateral plane separately
    (3,  6,  "mixamorig:Spine"),
    (6,  9,  "mixamorig:Spine1"),
    (9,  12, "mixamorig:Spine2"),
    (12, 15, "mixamorig:Neck"),
    (13, 16, "mixamorig:LeftShoulder"),
    (16, 18, "mixamorig:LeftArm"),
    (18, 20, "mixamorig:LeftForeArm"),
    (14, 17, "mixamorig:RightShoulder"),
    (17, 19, "mixamorig:RightArm"),
    (19, 21, "mixamorig:RightForeArm"),
    (1,  4,  "mixamorig:LeftUpLeg"),
    (4,  7,  "mixamorig:LeftLeg"),
    (7,  10, "mixamorig:LeftFoot"),
    (2,  5,  "mixamorig:RightUpLeg"),
    (5,  8,  "mixamorig:RightLeg"),
    (8,  11, "mixamorig:RightFoot"),
]


def unit(v):
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def align_mat(a, b):
    a, b = unit(a), unit(b)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1.0 - 1e-10:
        return np.eye(3)
    if d < -1.0 + 1e-10:
        axis = unit(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]))
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    q = np.r_[np.cross(a, b), 1.0 + d]
    return Rotation.from_quat(q).as_matrix()


def frame_from_axes(left_vec, up_vec):
    y = unit(up_vec)
    x = unit(left_vec - np.dot(left_vec, y) * y)
    z = unit(np.cross(x, y))
    return np.stack([x, y, z], axis=1)


def cont_quat(q_wxyz):
    out = q_wxyz.copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0:
            out[t] = -out[t]
    return out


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
    return gpos


def main():
    cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))
    rig = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    rest = np.zeros((52, 3), dtype=np.float64)
    for j in range(52):
        pj = int(parents[j])
        rest[j] = offsets[j] if pj < 0 else rest[pj] + offsets[j]

    # Map bone names to (j_idx, child_rest_vec)
    CHILD_MAP = {
        "mixamorig:Spine": "mixamorig:Spine1",
        "mixamorig:Spine1": "mixamorig:Spine2",
        "mixamorig:Spine2": "mixamorig:Neck",
        "mixamorig:Neck": "mixamorig:Head",
        "mixamorig:LeftShoulder": "mixamorig:LeftArm",
        "mixamorig:LeftArm": "mixamorig:LeftForeArm",
        "mixamorig:LeftForeArm": "mixamorig:LeftHand",
        "mixamorig:RightShoulder": "mixamorig:RightArm",
        "mixamorig:RightArm": "mixamorig:RightForeArm",
        "mixamorig:RightForeArm": "mixamorig:RightHand",
        "mixamorig:LeftUpLeg": "mixamorig:LeftLeg",
        "mixamorig:LeftLeg": "mixamorig:LeftFoot",
        "mixamorig:LeftFoot": "mixamorig:LeftToeBase",
        "mixamorig:RightUpLeg": "mixamorig:RightLeg",
        "mixamorig:RightLeg": "mixamorig:RightFoot",
        "mixamorig:RightFoot": "mixamorig:RightToeBase",
    }

    for vn, vcfg in cfg["videos"].items():
        nb_frames = int(vcfg["nb_frames"])
        win_lo, win_hi = vcfg["unimate_window"]
        for seed in (42, 43):
            res_path = EXP / "intermediate" / vn / f"dancingbox_m1_s{seed}" / "official/results.npy"
            r = np.load(res_path, allow_pickle=True).item()
            pts20 = r["motion"][0].transpose(2, 0, 1).astype(np.float64)  # (T20, 22, 3)
            T20 = pts20.shape[0]
            t20 = np.arange(T20, dtype=np.float64) / 20.0

            # Compute scale from leg height ratio so X-Bot root displacement matches physical scale
            src_leg = 0.5 * (np.linalg.norm(pts20[0, 1] - pts20[0, 4]) + np.linalg.norm(pts20[0, 4] - pts20[0, 7])
                             + np.linalg.norm(pts20[0, 2] - pts20[0, 5]) + np.linalg.norm(pts20[0, 5] - pts20[0, 8]))
            tgt_leg = 0.5 * (np.linalg.norm(rest[names.index("mixamorig:LeftUpLeg")] - rest[names.index("mixamorig:LeftLeg")])
                             + np.linalg.norm(rest[names.index("mixamorig:LeftLeg")] - rest[names.index("mixamorig:LeftFoot")])
                             + np.linalg.norm(rest[names.index("mixamorig:RightUpLeg")] - rest[names.index("mixamorig:RightLeg")])
                             + np.linalg.norm(rest[names.index("mixamorig:RightLeg")] - rest[names.index("mixamorig:RightFoot")]))
            scale = float(tgt_leg / max(src_leg, 1e-6))

            # Build per-frame local quaternions on 20 Hz grid
            local20 = np.zeros((T20, 52, 4), dtype=np.float64)
            local20[:, :, 0] = 1.0
            root20 = np.zeros((T20, 3), dtype=np.float64)
            # Align frame-0 Hips XZ to 0, ground lowest foot at rest foot height!
            foot_min_0 = min(pts20[0, 7, 1], pts20[0, 8, 1])
            rest_foot_y = min(rest[names.index("mixamorig:LeftFoot"), 1], rest[names.index("mixamorig:RightFoot"), 1])
            for t in range(T20):
                P = pts20[t]
                grot = [np.eye(3) for _ in range(52)]
                # Hips orientation from hip-left & spine-up
                R_hips = frame_from_axes(P[1] - P[2], P[3] - P[0])
                grot[0] = R_hips
                local20[t, 0] = Rotation.from_matrix(R_hips).as_quat()[[3, 0, 1, 2]]
                # Ordered bone alignment
                for p22, c22, jname in BONE_MAP[1:]:
                    j = names.index(jname)
                    cj = names.index(CHILD_MAP[jname])
                    d_src = P[c22] - P[p22]
                    d_rest = rest[cj] - rest[j]
                    R_w = align_mat(d_rest, d_src)
                    grot[j] = R_w
                    R_loc = grot[int(parents[j])].T @ R_w
                    local20[t, j] = Rotation.from_matrix(R_loc).as_quat()[[3, 0, 1, 2]]
                # Propagate unmapped children (fingers, head) with parent world rotation
                for j in range(52):
                    if names[j] not in CHILD_MAP and j != 0:
                        grot[j] = grot[int(parents[j])]
                # Root translation preserving vertical motion relative to rest floor
                root20[t] = np.array([
                    (P[0, 0] - pts20[0, 0, 0]) * scale,
                    rest_foot_y + (P[0, 1] - foot_min_0) * scale,
                    (P[0, 2] - pts20[0, 0, 2]) * scale,
                ])

            # Resample 20 Hz -> exact 30 Hz (NO speed change!)
            t30 = np.arange(nb_frames, dtype=np.float64) / 30.0
            t_clamped = np.clip(t30, t20[0], t20[-1])
            local30 = np.zeros((nb_frames, 52, 4), dtype=np.float64)
            for j in range(52):
                q_c = cont_quat(local20[:, j])[:, [1, 2, 3, 0]]
                if np.max(np.abs(q_c - q_c[0])) < 1e-10:
                    local30[:, j] = q_c[0, [3, 0, 1, 2]]
                else:
                    rq = Slerp(t20, Rotation.from_quat(q_c))(t_clamped).as_quat()[:, [3, 0, 1, 2]]
                    local30[:, j] = cont_quat(rq)
            root30 = np.stack([np.interp(t_clamped, t20, root20[:, d]) for d in range(3)], axis=-1)
            gpos30 = fk_52(local30, root30, offsets, parents)

            # Save full and win60
            for scope, sl in ((f"M1_dancingbox_full_s{seed}", slice(0, nb_frames)),
                              (f"M1_dancingbox_win60_s{seed}", slice(win_lo, win_hi))):
                out_d = EXP / "animations" / vn / scope
                out_d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_d / "motion.npz",
                    global_positions=gpos30[sl],
                    local_rotations=local30[sl],
                    joint_names=np.asarray(names),
                    parents=parents,
                    tpos_offsets=offsets,
                    fps=30,
                    source_indices=np.arange(nb_frames)[sl],
                )
            print(f"Converted M1 {vn} s{seed}: T20={T20} -> T30={nb_frames}, scale={scale:.3f}, Hips0.y={root30[0,1]:.3f}")


if __name__ == "__main__":
    main()
