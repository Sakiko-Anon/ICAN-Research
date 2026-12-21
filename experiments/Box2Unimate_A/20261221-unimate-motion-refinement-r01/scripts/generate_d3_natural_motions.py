#!/usr/bin/env python3
"""Generate 12 diverse, UniMate-independent natural humanoid motions (D3)
using DancingBox's HumanML3D text-to-motion model (s2motion env),
then retarget cleanly to X-Bot 52 joints @ 30 FPS (61 poses -> 60 feature frames).

Strictly separated into:
  - dev set  (N01..N06): used for prototyping & tuning refinement strength
  - test set (N07..N12): held-out evaluation set (never used for tuning!)

NOTE ON PROVENANCE: D3 clips come from HumanML3D diffusion (DancingBox MoGen),
NOT UniMate and NOT raw optical MoCap GT. They provide complex natural full-body
coordination independent of UniMate.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
DB_DIR = Path("/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step2_motion")
CKPT = DB_DIR / "ckpt/model.pt"
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")

CLIPS = [
    # Dev set (6 clips)
    ("N01_walk",           "dev",  "walk",        "a person walks forward steadily", 101),
    ("N02_squat",          "dev",  "squat",       "a person squats down and stands back up", 102),
    ("N03_jump",           "dev",  "jump",        "a person jumps up into the air and lands on both feet", 103),
    ("N04_wave",           "dev",  "wave",        "a person stands and waves their right hand", 104),
    ("N05_turn",           "dev",  "turn",        "a person turns around in place to face the opposite direction", 105),
    ("N06_arm_swing_step", "dev",  "coordinated", "a person steps forward while swinging both arms widely", 106),
    # Held-out test set (6 clips)
    ("N07_run",            "test", "run",         "a person runs forward quickly", 201),
    ("N08_walk_turn",      "test", "turn",        "a person walks forward and turns to the left", 202),
    ("N09_squat_hold",     "test", "squat",       "a person bends their knees deeply to squat down", 203),
    ("N10_jump_forward",   "test", "jump",        "a person jumps forward and lands softly", 204),
    ("N11_wave_left",      "test", "wave",        "a person waves hello with their left arm", 205),
    ("N12_punch_kick",     "test", "coordinated", "a person throws a punch and kicks their right leg forward", 206),
]

BONE_MAP = [
    (0,  3,  "mixamorig:Hips"),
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


def retarget_20hz_to_xbot30(pts20_all, names, parents, offsets, rest):
    # Pick highest-energy 41-frame (2.0s @ 20Hz) window!
    T_all = pts20_all.shape[0]
    win20 = 41
    vel = np.linalg.norm(np.diff(pts20_all, axis=0), axis=-1).mean(axis=-1)
    best_lo, best_e = 0, -1.0
    for lo in range(0, max(1, T_all - win20 + 1)):
        e = float(vel[lo:lo + win20 - 1].sum())
        if e > best_e:
            best_e = e
            best_lo = lo
    pts20 = pts20_all[best_lo:best_lo + win20].astype(np.float64)
    T20 = pts20.shape[0]
    t20 = np.arange(T20, dtype=np.float64) / 20.0

    src_leg = 0.5 * (np.linalg.norm(pts20[0, 1] - pts20[0, 4]) + np.linalg.norm(pts20[0, 4] - pts20[0, 7])
                     + np.linalg.norm(pts20[0, 2] - pts20[0, 5]) + np.linalg.norm(pts20[0, 5] - pts20[0, 8]))
    tgt_leg = 0.5 * (np.linalg.norm(rest[names.index("mixamorig:LeftUpLeg")] - rest[names.index("mixamorig:LeftLeg")])
                     + np.linalg.norm(rest[names.index("mixamorig:LeftLeg")] - rest[names.index("mixamorig:LeftFoot")])
                     + np.linalg.norm(rest[names.index("mixamorig:RightUpLeg")] - rest[names.index("mixamorig:RightLeg")])
                     + np.linalg.norm(rest[names.index("mixamorig:RightLeg")] - rest[names.index("mixamorig:RightFoot")]))
    scale = float(tgt_leg / max(src_leg, 1e-6))

    local20 = np.zeros((T20, 52, 4), dtype=np.float64)
    local20[:, :, 0] = 1.0
    root20 = np.zeros((T20, 3), dtype=np.float64)
    foot_min_all = float(np.min(pts20[:, [7, 8, 10, 11], 1]))
    rest_toe_y = float(min(rest[names.index("mixamorig:LeftToeBase"), 1], rest[names.index("mixamorig:RightToeBase"), 1]))

    for t in range(T20):
        P = pts20[t]
        grot = [np.eye(3) for _ in range(52)]
        R_hips = frame_from_axes(P[1] - P[2], P[3] - P[0])
        grot[0] = R_hips
        local20[t, 0] = Rotation.from_matrix(R_hips).as_quat()[[3, 0, 1, 2]]
        for p22, c22, jname in BONE_MAP[1:]:
            j = names.index(jname)
            cj = names.index(CHILD_MAP[jname])
            R_w = align_mat(rest[cj] - rest[j], P[c22] - P[p22])
            grot[j] = R_w
            R_loc = grot[int(parents[j])].T @ R_w
            local20[t, j] = Rotation.from_matrix(R_loc).as_quat()[[3, 0, 1, 2]]
        for j in range(52):
            if names[j] not in CHILD_MAP and j != 0:
                grot[j] = grot[int(parents[j])]
        root20[t] = np.array([
            (P[0, 0] - pts20[0, 0, 0]) * scale,
            rest_toe_y + (P[0, 1] - foot_min_all) * scale,
            (P[0, 2] - pts20[0, 0, 2]) * scale,
        ])

    # Physical-time resample 20 Hz -> 30 FPS (61 poses = 2.00s -> 60 UniMate feature frames!)
    t30 = np.arange(61, dtype=np.float64) / 30.0
    t_c = np.clip(t30, t20[0], t20[-1])
    local30 = np.zeros((61, 52, 4), dtype=np.float64)
    for j in range(52):
        qc = cont_quat(local20[:, j])[:, [1, 2, 3, 0]]
        if np.max(np.abs(qc - qc[0])) < 1e-10:
            local30[:, j] = qc[0, [3, 0, 1, 2]]
        else:
            rq = Slerp(t20, Rotation.from_quat(qc))(t_c).as_quat()[:, [3, 0, 1, 2]]
            local30[:, j] = cont_quat(rq)
    root30 = np.stack([np.interp(t_c, t20, root20[:, d]) for d in range(3)], axis=-1)
    gpos30 = fk_52(local30, root30, offsets, parents)
    # Final exact grounding across sequence (lowest toe/foot sits on y = 0.0)
    floor_y = float(np.min(gpos30[:, [8, 9, 13, 14], 1]))
    root30[:, 1] -= floor_y
    gpos30[:, :, 1] -= floor_y
    return gpos30, local30, root30, best_lo, best_e, scale


def main():
    rig = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    rest = np.zeros((52, 3), dtype=np.float64)
    for j in range(52):
        pj = int(parents[j])
        rest[j] = offsets[j] if pj < 0 else rest[pj] + offsets[j]

    os.chdir(DB_DIR)
    sys.path.insert(0, str(DB_DIR))
    import torch
    from utils.parser_util import generate_args
    from utils.fixseed import fixseed
    from utils import dist_util
    from utils.model_util import create_model_and_diffusion, load_model_wo_clip
    from model.cfg_sampler import ClassifierFreeSampleModel
    from data_loaders.tensors import collate
    from data_loaders.humanml.scripts.motion_process import recover_from_ric

    sys.argv = [
        sys.argv[0],
        "--model_path", str(CKPT),
        "--no_dataset",
        "--text_prompt", "walk",
        "--num_samples", "1",
        "--num_repetitions", "1",
        "--seed", "42",
    ]
    args = generate_args()
    dist_util.setup_dist(args.device)
    mean = np.load("./dataset/HumanML3D/Mean.npy")
    std = np.load("./dataset/HumanML3D/Std.npy")
    model, diffusion = create_model_and_diffusion(args, None)
    state_dict = torch.load(args.model_path, map_location="cpu")
    load_model_wo_clip(model, state_dict)
    if args.cfg_scale != 1:
        model = ClassifierFreeSampleModel(model)
    model.to(dist_util.dev())
    model.eval()
    print("[D3] Loaded DancingBox HumanML3D model ONCE.", flush=True)

    # Batch all 12 prompts in 2 batches of 6 (fast!)
    n_frames = 80  # 4.0s @ 20 Hz -> pick most active 2.0s window!
    manifest = {}
    out_root = EXP / "inputs/natural_motion"
    out_root.mkdir(parents=True, exist_ok=True)

    for b_start in range(0, len(CLIPS), 6):
        chunk = CLIPS[b_start:b_start + 6]
        B = len(chunk)
        fixseed(42 + b_start)
        lengths = torch.full((B,), n_frames, dtype=torch.long, device=dist_util.dev())
        mask = torch.ones((B, 1, 1, n_frames), dtype=torch.bool, device=dist_util.dev())
        model_kwargs = {
            "y": {
                "mask": mask,
                "lengths": lengths,
                "text": [c[3] for c in chunk],
                "scale": torch.ones(B, device=dist_util.dev()) * args.cfg_scale,
                "hint": torch.zeros((B, n_frames, 552), dtype=torch.float32, device=dist_util.dev()),
            }
        }
        with torch.inference_mode():
            sample = diffusion.p_sample_loop(
                model,
                (B, model.njoints, model.nfeats, n_frames),
                clip_denoised=False,
                model_kwargs=model_kwargs,
                skip_timesteps=0,
                init_image=None,
                progress=False,
                dump_steps=None,
                noise=None,
                const_noise=False,
            )
        # Convert HumanML263 -> 22-joint XYZ
        sample = sample.permute(0, 2, 3, 1) * torch.from_numpy(std).to(sample) + torch.from_numpy(mean).to(sample)
        sample = sample.float().cpu()
        xyz_all = recover_from_ric(sample, 22).numpy()  # (B, 1, T, 22, 3)

        for i, (cid, split, cat, prompt, seed) in enumerate(chunk):
            pts20 = xyz_all[i, 0]
            gpos30, local30, root30, best_lo, best_e, scale = retarget_20hz_to_xbot30(pts20, names, parents, offsets, rest)
            np.savez_compressed(
                out_root / f"{cid}.npz",
                global_positions=gpos30.astype(np.float64),
                local_rotations=local30.astype(np.float64),
                root_pos=root30.astype(np.float64),
                joint_names=np.asarray(names),
                parents=parents,
                tpos_offsets=offsets,
                fps=30,
                raw_humanml22_20hz=pts20.astype(np.float32),
            )
            root_disp = float(np.linalg.norm(gpos30[-1, 0, [0, 2]] - gpos30[0, 0, [0, 2]]))
            y_range = float(gpos30[:, 0, 1].max() - gpos30[:, 0, 1].min())
            hand_disp = float(np.max(np.linalg.norm(gpos30[:, 20] - gpos30[0, 20], axis=-1)))
            manifest[cid] = {
                "split": split,
                "category": cat,
                "prompt": prompt,
                "source": "DancingBox HumanML3D diffusion (unconstrained text-to-motion, independent of UniMate)",
                "raw_fps": 20,
                "raw_frames": n_frames,
                "selected_win20_start": int(best_lo),
                "win20_energy": round(best_e, 4),
                "target_fps": 30,
                "n_poses": 61,
                "n_features": 60,
                "scale_to_xbot": round(scale, 4),
                "root_xz_disp_bu": round(root_disp, 3),
                "root_y_range_bu": round(y_range, 3),
                "left_hand_max_disp_bu": round(hand_disp, 3),
            }
            print(f"[D3] {cid:20s} [{split:4s}|{cat:11s}] lo20={best_lo:02d} E={best_e:.2f} root_xz={root_disp:.2f} y_rng={y_range:.2f} lhand={hand_disp:.2f}", flush=True)

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== D3 GENERATED: {len(manifest)} natural X-Bot 52 clips -> {out_root} ===", flush=True)


if __name__ == "__main__":
    main()
