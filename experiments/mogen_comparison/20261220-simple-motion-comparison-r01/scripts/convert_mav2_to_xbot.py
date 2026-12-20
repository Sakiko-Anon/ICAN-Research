#!/usr/bin/env python3
"""Parse MoCapAnything V2 52-joint X-Bot BVH -> canonical X-Bot 52-joint motion.npz (30 FPS).

Preserves exact X-Bot T-pose rest pose and bone lengths; resamples ONLY if frame count differs.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
RIG_COND = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261210-video01-mogen-comparison-r01\box2unimate_a\rig52\cond.npy")


def parse_bvh(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    names = []
    parents = []
    channels = []
    stack = []
    i = 0
    in_end = False
    while i < len(lines):
        s = lines[i].strip()
        i += 1
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            nm = s.split(None, 1)[1].strip()
            p = stack[-1] if stack else -1
            idx = len(names)
            names.append(nm)
            parents.append(p)
            channels.append([])
            stack.append(idx)
            in_end = False
        elif s.startswith("End Site"):
            in_end = True
            stack.append(-999)
        elif s.startswith("CHANNELS ") and not in_end and stack:
            parts = s.split()
            channels[stack[-1]] = parts[2:]
        elif s == "}":
            if stack:
                popped = stack.pop()
                if popped == -999:
                    in_end = False
        elif s.startswith("MOTION"):
            break
    n_frames = 0
    frame_time = 1.0 / 30.0
    while i < len(lines):
        s = lines[i].strip()
        i += 1
        if s.startswith("Frames:"):
            n_frames = int(s.split(":", 1)[1].strip())
        elif s.startswith("Frame Time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            break
    data = []
    for line in lines[i:]:
        s = line.strip()
        if not s:
            continue
        data.append([float(x) for x in s.split()])
    arr = np.asarray(data, dtype=np.float64)
    assert len(arr) >= 1
    return names, parents, channels, arr, frame_time


def euler_from_channels(vals, ch_names):
    """Build local 3x3 rotation matrix from BVH channel order (extrinsic/intrinsic convention: R = R1 @ R2 @ R3)."""
    R = np.eye(3, dtype=np.float64)
    for v, ch in zip(vals, ch_names):
        if ch == "Xrotation":
            R = R @ Rotation.from_euler("x", v, degrees=True).as_matrix()
        elif ch == "Yrotation":
            R = R @ Rotation.from_euler("y", v, degrees=True).as_matrix()
        elif ch == "Zrotation":
            R = R @ Rotation.from_euler("z", v, degrees=True).as_matrix()
    return R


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


def cont_quat(q_wxyz):
    out = q_wxyz.copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0:
            out[t] = -out[t]
    return out


def main():
    cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))
    rig = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    tgt_names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    rest = np.zeros((52, 3), dtype=np.float64)
    for j in range(52):
        pj = int(parents[j])
        rest[j] = offsets[j] if pj < 0 else rest[pj] + offsets[j]

    for vn, vcfg in cfg["videos"].items():
        nb_frames = int(vcfg["nb_frames"])
        win_lo, win_hi = vcfg["unimate_window"]
        bvh_candidates = list((EXP / "mocap" / vn / "mav2_raw").rglob("*rot6d_pred.bvh"))
        if not bvh_candidates:
            print(f"MISSING MAV2 BVH for {vn}")
            continue
        bvh_path = bvh_candidates[0]
        src_names, src_parents, channels, arr, ft = parse_bvh(bvh_path)
        T = arr.shape[0]
        # Map channel offsets
        col_off = {}
        c = 0
        for j, nm in enumerate(src_names):
            col_off[nm] = (c, channels[j])
            c += len(channels[j])

        local = np.zeros((T, 52, 4), dtype=np.float64)
        local[:, :, 0] = 1.0
        root_pos = np.tile(rest[0][None], (T, 1))
        mapped = 0
        for j, nm in enumerate(tgt_names):
            if nm not in col_off:
                continue
            mapped += 1
            start_c, chs = col_off[nm]
            for t in range(T):
                vals = arr[t, start_c:start_c + len(chs)]
                R = euler_from_channels(vals, chs)
                local[t, j] = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
                if j == 0 and "Xposition" in chs:
                    px = vals[chs.index("Xposition")]
                    py = vals[chs.index("Yposition")]
                    pz = vals[chs.index("Zposition")]
                    if t == 0:
                        p0 = np.array([px, py, pz])
                    root_pos[t] = rest[0] + (np.array([px, py, pz]) - p0)
        for j in range(52):
            local[:, j] = cont_quat(local[:, j])

        # Align exact frame count (pad last frame or slice if ±1 frame)
        if T < nb_frames:
            pad_n = nb_frames - T
            local = np.concatenate([local, np.repeat(local[-1:], pad_n, axis=0)], axis=0)
            root_pos = np.concatenate([root_pos, np.repeat(root_pos[-1:], pad_n, axis=0)], axis=0)
        elif T > nb_frames:
            local = local[:nb_frames]
            root_pos = root_pos[:nb_frames]

        gpos = fk_52(local, root_pos, offsets, parents)
        for scope, sl in (("M4_mocapanything_v2", slice(0, nb_frames)),
                          ("M4_mocapanything_v2_win60", slice(win_lo, win_hi))):
            out_d = EXP / "animations" / vn / scope
            out_d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_d / "motion.npz",
                global_positions=gpos[sl],
                local_rotations=local[sl],
                joint_names=np.asarray(tgt_names),
                parents=parents,
                tpos_offsets=offsets,
                fps=30,
                source_indices=np.arange(nb_frames)[sl],
            )
        print(f"Converted MAV2 {vn}: bvh_frames={T} -> {nb_frames}, mapped={mapped}/52, ft={ft:.6f}")


if __name__ == "__main__":
    main()
