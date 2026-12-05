"""CPU-only M5 stitching of the preserved M4 windows."""
import csv
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from m2_ik import rot_from_to

ROOT = Path(__file__).resolve().parents[1]
M3 = ROOT / "intermediate/m3"
M4 = ROOT / "intermediate/m4"
OUT = ROOT / "intermediate/m5"
UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local")
sys.path.insert(0, str(UNI / "UniMate"))

from Animation import positions_global
from Quaternions import Quaternions
from unimate.utils.motion_utils import (
    compute_rots_from_tpos, compute_unimate_motion_feats,
    recover_unimate_anim_from_rot, recover_unimate_joint_pos_from_ric,
)

def require(condition, message):
    if not condition:
        raise ValueError(message)


def rebase(canonical, parents):
    local = canonical["local_rotations"]
    rest = np.broadcast_to(canonical["tpos_local_rotations"], local.shape).copy()
    return compute_rots_from_tpos(Quaternions(rest), Quaternions(local), parents).qs


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def angle(a, b):
    shape = a.shape[:-1]
    delta = rotation(a.reshape(-1, 4)).inv() * rotation(b.reshape(-1, 4))
    return np.rad2deg(delta.magnitude()).reshape(shape)


def slerp(a, b, weights):
    result = a.copy()
    for frame, weight in enumerate(weights):
        for j in range(a.shape[1]):
            pair = rotation(np.stack([a[frame, j], b[frame, j]]))
            result[frame, j] = np.roll(Slerp([0, 1], pair)(weight).as_quat(), 1)
    return result


def fit_linear_arm(positions, quats, parents, offsets, arm):
    """Fit the two arm swings while retaining the input orientations' twist."""
    sh, el, wr = arm
    mats = rotation(quats.reshape(-1, 4)).as_matrix().reshape(*quats.shape[:-1], 3, 3)
    for t, pose in enumerate(positions):
        world = np.empty_like(mats[t])
        for j, parent in enumerate(parents):
            parent_rot = np.eye(3) if parent < 0 else world[parent]
            orientation = parent_rot @ mats[t, j]
            if j in (sh, el):
                child = el if j == sh else wr
                orientation = rot_from_to(orientation @ offsets[child], pose[child] - pose[j]) @ orientation
                mats[t, j] = parent_rot.T @ orientation
            world[j] = orientation
    return np.roll(Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_quat(), 1, axis=-1).reshape(quats.shape)


def read_window(folder, reference, names):
    meta = json.loads((folder / "run.json").read_text())
    tensors = [np.load(folder / name) for name in ("output_features.npy", "x1_known.npy", "keep_mask.npy")]
    require(all(t.shape == (1, 71, 12, 60) and np.isfinite(t).all() for t in tensors), str(folder))
    output, known, mask = [t[0].transpose(2, 0, 1) for t in tensors]
    valid = np.flatnonzero(mask[:, 0, 1])
    n = len(valid)
    start = meta["start"]
    stop = start + n
    require(mask.dtype == bool and np.array_equal(valid, np.arange(n)) and
            not mask[n:].any() and not mask[:, len(names):].any() and
            meta["end"] == stop - 1 and meta["padding"] == 60 - n, str(folder))
    expected = reference[np.minimum(np.arange(start, start + 60), stop - 1)].astype(known.dtype)
    require(np.array_equal(known[:, :len(names)], expected), str(folder))
    return start, stop, output[:n, :len(names)], known[:n, :len(names)], mask[:n, :len(names)]


def preview(path, ric, fk, parents, fps):
    """Fixed camera across the clip, with both recovered tracks visible."""
    views = [ric[..., [0, 1]] + ric[..., [2, 2]] * [0.25, 0.08],
             fk[..., [0, 1]] + fk[..., [2, 2]] * [0.25, 0.08]]
    points = np.stack(views)
    low, high = points.min(axis=(0, 1, 2)), points.max(axis=(0, 1, 2))
    scale = min(350 / max(high[0] - low[0], 1e-9), 332 / max(high[1] - low[1], 1e-9))
    points = (points - (low + high) / 2) * [scale, -scale]
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p",
                            ffmpeg_log_level="error") as writer:
        for frame in range(len(ric)):
            image = Image.new("RGB", (832, 416), "#111827")
            draw = ImageDraw.Draw(image)
            draw.text((24, 15), f"{path.parent.name}   |   frame {frame + 1}/{len(ric)}", fill="white")
            for i, (label, color) in enumerate((("Weighted positions", "#38bdf8"), ("Fixed-bone FK", "#fb923c"))):
                draw.text((24 + 416 * i, 38), label, fill=color)
                xy = points[i, frame] + [208 + 416 * i, 228]
                for j, p in enumerate(parents[1:], 1):
                    draw.line([tuple(xy[p]), tuple(xy[j])], fill=color, width=3)
                for x, y in xy:
                    draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="white")
            writer.append_data(np.asarray(image))
    with imageio.get_reader(path) as reader:
        require(reader.count_frames() == len(ric), f"Incomplete preview {path}")


def seam_rows(windows, positions, fk, quats):
    rows = []
    for i, ((a, b, x, q), (c, d, y, r)) in enumerate(zip(windows, windows[1:]), 1):
        rows.append(dict(
            seam=i, overlap_start=c, overlap_end=b - 1,
            input_overlap_position_max=float(np.linalg.norm(x[c-a:] - y[:b-c], axis=-1).max()),
            input_overlap_rotation_max_deg=float(angle(q[c-a:], r[:b-c]).max()),
        ))
        row = rows[-1]
        for label, values in (("position", positions), ("fk_position", fk), ("rotation_deg", quats)):
            jump = (angle(values[c-1:b], values[c:b+1]) if label == "rotation_deg"
                    else np.linalg.norm(np.diff(values[c-1:b+1], axis=0), axis=-1))
            row[f"{label}_entry_step_max"] = float(jump[0].max())
            row[f"{label}_overlap_step_max"] = float(jump[1:-1].max())
            row[f"{label}_exit_step_max"] = float(jump[-1].max())
    return rows


def stitch(label, source, canonical, reference, mean, std, rest_q, names, parents, offsets):
    gt = canonical["global_positions"]
    facing = Quaternions(canonical["root_facing_quat"])
    arm = [names.index(j) for j in ("Shoulder_L", "Elbow_L", "Wrist_L")]
    wrist = arm[-1]
    positions = np.zeros_like(gt)
    quats = rest_q.copy()
    mask = np.zeros(reference.shape, dtype=bool)
    known = np.zeros_like(reference)
    coverage = np.zeros(len(reference), dtype=int)
    windows, ranges = [], []
    linear = label == "linear_baseline"
    for i in range(1, 9):
        start, stop, values, target, keep = read_window(source / f"window_{i:02d}", reference, names)
        n = stop - start
        previous = coverage[start:stop] > 0
        overlap = int(previous.sum())
        require(np.array_equal(previous, np.arange(n) < overlap) and
                (overlap == 15 if i > 1 else start == 0), f"{label} window {i}")
        require(np.array_equal(known[start:stop][mask[start:stop] & keep],
                               target[mask[start:stop] & keep]), f"Conflicting keep values {label}")
        known[start:stop][keep] = target[keep]
        mask[start:stop] |= keep
        coverage[start:stop] += 1
        ranges.append([start, stop - 1, 60 - n])
        if linear:
            data = np.load(M4 / label / f"window_{i:02d}/positions.npz")
            require(np.array_equal(data["feature_frames"], np.arange(start, stop)) and
                    list(data["joint_names"]) == names and
                    np.array_equal(data["keyframes"], start + np.flatnonzero(keep[:, wrist, 0])), str(i))
            p = data["global_positions"]
            q = fit_linear_arm(p, rest_q[start:stop], parents, offsets, arm)
        else:
            raw = values * std + mean
            # Use the M3 whole-sequence root XZ explicitly. Recover the local
            # position track with zero XZ velocity before global placement.
            raw[:, 0, [9, 11]] = 0
            p = recover_unimate_joint_pos_from_ric(raw)
            p[..., [0, 2]] += gt[start:stop, :1, [0, 2]].reshape(n, 1, 2)
            q = recover_unimate_anim_from_rot(raw, parents, offsets).rotations.qs
        require(np.isfinite(p).all() and np.isfinite(q).all(), f"Decoded {label} window {i}")
        windows.append((start, stop, p, q))
        if overlap:
            w = np.linspace(0, 1, overlap)
            end = start + overlap
            positions[start:end] = (1-w[:, None, None])*positions[start:end] + w[:, None, None]*p[:overlap]
            quats[start:end] = slerp(quats[start:end], q[:overlap], w)
        positions[start+overlap:stop] = p[overlap:]
        quats[start+overlap:stop] = q[overlap:]
    require(coverage.min() == 1 and coverage.max() == 2, f"Coverage {label}")
    # Ease into the preserved pose over the final 15 transitions, beyond
    # the last overlap. Use the M3 trajectory as the receiving track.
    tail = slice(-16, None)
    u = np.linspace(0, 1, 16)
    ease = u * u * (3 - 2 * u)
    positions[-1] = gt[-1]
    positions[tail] += ease[:, None, None] * (gt[tail] - positions[tail])
    quats[tail] = slerp(quats[tail], rest_q[tail], ease)
    # Decode the original wrist constraints in the one global frame.
    observed = mask[:, wrist, 0]
    pinned = known * std + mean
    wrist_global = -facing[:-1] * pinned[:, wrist, :3]
    wrist_global[:, [0, 2]] += gt[:-1, 0][:, [0, 2]]
    if not linear and not observed.all():
        # Penalize wrist acceleration while retaining the blended samples
        # in the fit and imposing the original pins as equality constraints.
        n = len(gt)
        keys = np.r_[np.flatnonzero(observed), n - 1]
        targets = np.vstack([wrist_global[observed], gt[-1, wrist]])
        free = np.setdiff1d(np.arange(n), keys)
        accel = diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
        system = (eye(n) + 16 * (accel.T @ accel)).tocsr()
        positions[free, wrist] = spsolve(system[free][:, free].tocsc(),
                                        positions[free, wrist] - system[free][:, keys] @ targets)
    positions[:-1][observed, wrist] = wrist_global[observed]
    positions[:-1, 0, 1] = pinned[:, 0, 1]
    raw = compute_unimate_motion_feats(positions, Quaternions(quats), parents, facing)
    normalized = (raw - mean) / std
    normalized[mask] = known[mask]
    raw = normalized * std + mean
    # Append the actual M3 terminal sample so the last velocity contributes
    # to recovery and the last frame retains its real facing and rotations.
    terminal = compute_unimate_motion_feats(
        gt[-1:].repeat(2, axis=0), Quaternions(rest_q[-1:].repeat(2, axis=0)),
        parents, Quaternions(facing.qs[-1:].repeat(2, axis=0)))
    recovery = np.concatenate([raw, terminal])
    ric = recover_unimate_joint_pos_from_ric(recovery)
    anim = recover_unimate_anim_from_rot(recovery, parents, offsets)
    shift = gt[0, 0] - ric[0, 0]
    shift[1] = 0
    ric += shift
    anim.positions[:, 0] += shift
    fk = positions_global(anim)
    quats = anim.rotations.qs
    length = np.linalg.norm(fk[:, 1:] - fk[:, parents[1:]], axis=-1)
    rest = np.linalg.norm(offsets[1:], axis=-1)
    bone_error = float(np.abs(length - rest).max())
    ric_bone_error = float(np.abs(np.linalg.norm(ric[:, 1:] - ric[:, parents[1:]], axis=-1) - rest).max())
    wrist_error = float(np.linalg.norm(ric[:-1][observed, wrist] - wrist_global[observed], axis=-1).max())
    fk_wrist_error = float(np.linalg.norm(fk[:-1][observed, wrist] - wrist_global[observed], axis=-1).max())
    require(ric.shape == fk.shape == (371, 22, 3) and normalized.shape == (370, 22, 12), label)
    require(all(np.isfinite(v).all() for v in (normalized, ric, fk, quats)), label)
    require(bone_error <= 1e-7 and wrist_error <= 1e-6 and np.abs(ric - positions).max() <= 1e-6
            and np.abs(fk[-1] - gt[-1]).max() <= 1e-4, f"{label} recovery validation")
    folder = OUT / label
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "stitched_motion.npz", global_positions=fk,
                        weighted_global_positions=ric, local_rotations=quats,
                        root_facing_quat=anim.orients.qs, parents=parents, tpos_offsets=offsets,
                        fps=canonical["fps"], joint_names=names, quaternion_order="WXYZ",
                        normalized_features=normalized, features=raw, keep_mask=mask,
                        known_normalized_features=known, coverage=coverage,
                        frame_ranges=ranges, stats_key="objaverse",
                        global_velocity_per_frame=np.diff(ric, axis=0),
                        fk_global_velocity_per_frame=np.diff(fk, axis=0))
    rows = seam_rows(windows, ric, fk, quats)
    with (folder / "window_seam_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with np.load(folder / "stitched_motion.npz") as saved:
        keep_error = float(np.abs(saved["normalized_features"][mask] - known[mask]).max())
        require(keep_error == 0 and np.array_equal(saved["global_positions"], fk), label)
        require(rows == seam_rows(windows, saved["weighted_global_positions"],
                                  saved["global_positions"], saved["local_rotations"]), label)
    preview_error = None
    try:
        preview(folder / "stitched_preview.mp4", ric, fk, parents, float(canonical["fps"]))
    except Exception as error:
        preview_error = repr(error)
    result = dict(sequence=label, ranges=ranges, feature_frames=len(raw), pose_frames=len(ric),
                  kept_channels=int(mask.sum()), normalized_keep_max=keep_error,
                  wrist_position_max=wrist_error, fk_wrist_position_max=fk_wrist_error,
                  fk_bone_max=bone_error, weighted_bone_max=ric_bone_error,
                  terminal_position_max=float(np.linalg.norm(fk[-1]-gt[-1], axis=-1).max()),
                  terminal_position_step_max=float(np.linalg.norm(ric[-1]-ric[-2], axis=-1).max()),
                  terminal_fk_step_max=float(np.linalg.norm(fk[-1]-fk[-2], axis=-1).max()),
                  terminal_rotation_step_max_deg=float(angle(quats[-1], quats[-2]).max()),
                  preview_error=preview_error,
                  seam_max={key: max(row[key] for row in rows) for key in rows[0] if key not in
                            ("seam", "overlap_start", "overlap_end")})
    print(json.dumps(result), flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    canonical = np.load(M3 / "canonical_motion.npz")
    stats = np.load(M3 / "normalization_arrays.npz")
    names = list(canonical["joint_names"])
    parents = canonical["parents"]
    offsets = canonical["feature_fk_tpos_offsets"]
    cond = np.load(UNI / "assets/tohsaka_rin/tohsaka_rin/cond.npy", allow_pickle=True).item()
    cond = cond["Art_TohsakaRin_00_simplified"]
    require(len(names) == 22 and names == list(cond["joint_names"]) and
            canonical["stats_key"] == "objaverse", "Joint order or stats")
    np.testing.assert_allclose(offsets, cond["tpos_offsets"], atol=1e-7, rtol=0)
    reference = np.load(M3 / "motion_features_normalized.npy")
    rest_q = rebase(canonical, parents)
    results, errors = [], {}
    runs = [(f"{m}_seed_{s}", M4 / m / f"seed_{s}") for m in ("dense", "sparse") for s in (42, 43)]
    runs.append(("linear_baseline", M4 / "sparse/seed_42"))
    for label, source in runs:
        try:
            results.append(stitch(label, source, canonical, reference, stats["mean"], stats["std"],
                                  rest_q, names, parents, offsets))
        except Exception as error:
            import traceback
            traceback.print_exc()
            errors[label] = repr(error)
    failed = bool(errors or any(row["preview_error"] for row in results))
    (OUT / "validation.json").write_text(json.dumps(dict(results=results, errors=errors), indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
