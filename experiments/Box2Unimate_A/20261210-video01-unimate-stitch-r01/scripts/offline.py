
"""Reproduce the historical hard cut, audit full overlaps, and run cosine/SLERP."""
import argparse
import csv

import numpy as np

from context import BOX, CFG, GROUPS, LAYOUT, RUN, dump, historical, load_window, save_motion
from window_stitch import aligned_windows, blend, decode, encode, geo


def jointnorm(x):
    return np.linalg.norm(x, axis=-1)


def compare_overlap(tag, windows, poses, scale, names):
    joint_keys = ("Hips", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
                  "LeftForeArm", "RightForeArm", "LeftHand", "RightHand", "LeftFoot", "RightFoot")
    selected = {k: names.index("mixamorig:" + k) for k in joint_keys}
    rows = []
    velocity_rows = []
    for i, lo in enumerate(LAYOUT.starts[1:]):
        a, b = poses[i:i + 2]
        start = lo - LAYOUT.starts[i]
        length = LAYOUT.overlap
        ix = slice(start, start + length)
        fa, fb = windows[i][ix], windows[i + 1][:length]
        ric = jointnorm(a.ric[ix] - b.ric[:length]) / scale
        fk = jointnorm(a.fk[ix] - b.fk[:length]) / scale
        raw_position = jointnorm(fa[..., :3] - fb[..., :3]) / scale
        rot = geo(a.local[ix], b.local[:length])
        facing = geo(a.facing[ix], b.facing[:length])
        velocity = jointnorm(fa[..., 9:] - fb[..., 9:]) / scale
        for k in range(length):
            row = dict(group=tag, previous_start=LAYOUT.starts[i], next_start=lo, S=lo + k, k=k,
                       all_raw_RIC_rms_BU=float(np.sqrt(np.mean(raw_position[k] ** 2))),
                       all_world_RIC_rms_BU=float(np.sqrt(np.mean(ric[k] ** 2))),
                       all_FK_rms_BU=float(np.sqrt(np.mean(fk[k] ** 2))),
                       all_local_rot_mean_deg=float(rot[k].mean()), all_local_rot_max_deg=float(rot[k].max()),
                       facing_deg=float(facing[k]),
                       root_XZ_BU=float(jointnorm((a.root[start+k] - b.root[k])[[0, 2]]) / scale),
                       root_height_BU=float(abs(a.root[start+k, 1] - b.root[k, 1]) / scale))
            for name, j in selected.items():
                row[f"{name}_RIC_BU"] = ric[k, j]
                row[f"{name}_FK_BU"] = fk[k, j]
                row[f"{name}_local_deg"] = rot[k, j]
                if k:
                    row[f"{name}_previous_internal_step_BU"] = jointnorm(a.fk[start+k, j] - a.fk[start+k-1, j]) / scale
                    row[f"{name}_next_internal_step_BU"] = jointnorm(b.fk[k, j] - b.fk[k-1, j]) / scale
                else:
                    row[f"{name}_previous_internal_step_BU"] = ""
                    row[f"{name}_next_internal_step_BU"] = ""
            rows.append(row)
            v = dict(group=tag, previous_start=LAYOUT.starts[i], next_start=lo,
                     from_S=lo+k, to_S=lo+k+1, crosses_overlap_exit=k==length-1,
                     previous_destination_pose="terminal hold, root integrated" if k == length-1 else "generated",
                     model_velocity_difference_rms_BU_step=float(np.sqrt(np.mean(velocity[k] ** 2))))
            for name, j in selected.items():
                v[f"{name}_model_velocity_difference_BU_step"] = velocity[k, j]
                v[f"{name}_FK_velocity_disagreement_BU_step"] = jointnorm(
                    (a.fk[start+k+1, j]-a.fk[start+k, j])-(b.fk[k+1, j]-b.fk[k, j])) / scale
            velocity_rows.append(v)
    return rows, velocity_rows


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_group(tag, rig, scale, mean, std, target, smoke=False):
    parents, offsets, names = rig["parents"], rig["tpos_offsets"], rig["joint_names"]
    windows = [load_window(tag, lo) for lo in LAYOUT.starts]
    tol = CFG["acceptance"]["hard_condition_normalized_abs_lt"]
    residues = []
    for lo, (f, value, mask) in zip(LAYOUT.starts, windows):
        end = LAYOUT.end(lo)
        count = end - lo
        assert f.shape == (count, CFG["joints"], 12) and np.isfinite(f).all()
        packed = value[0, :CFG["joints"], :, :count].transpose(2, 0, 1)
        real_mask = mask[0, :CFG["joints"], :, :count].transpose(2, 0, 1)
        np.testing.assert_array_equal(packed, target[lo:end].astype("f4"))
        residual = float(np.max(np.abs(((f - mean) / std - packed)[real_mask])))
        assert residual < tol
        if count < CFG["window"]:
            assert mask[0, :CFG["joints"], :, count:].all()
            np.testing.assert_array_equal(value[0, :CFG["joints"], :, count:],
                                          np.repeat(value[0, :CFG["joints"], :, count-1:count],
                                                    CFG["window"]-count, axis=-1))
        residues.append(residual)
    raw = [win[0] for win in windows]
    features = LAYOUT.splice(raw)
    hard = decode(features, parents, offsets)
    out = RUN / "baseline" / tag
    with np.load(BOX / tag / "motion.npz") as prior, np.load(BOX / tag / "readback_glb.npz") as archived:
        pose_difference = float(jointnorm(hard.fk - prior["global_positions"]).max() / scale)
        assert pose_difference < 1e-10
        assert np.array_equal(prior["source_indices"], np.arange(CFG["poses"]))
        j = names.index("mixamorig:LeftHand")
        steps = jointnorm(np.diff(archived["global_positions"][:, j], axis=0))
        cuts = np.array(LAYOUT.starts[1:]) + LAYOUT.overlap
        p95 = float(np.percentile(np.delete(steps, cuts - 1), 95))
        worst = float(steps[cuts - 1].max())
    aligned = aligned_windows(raw, hard, LAYOUT, parents, offsets)
    mixed = blend(aligned, hard, LAYOUT, parents, offsets)
    unaffected = np.ones(CFG["poses"], dtype=bool)
    for lo in LAYOUT.starts[1:]:
        unaffected[lo:lo+LAYOUT.overlap] = False
    max_fk = float(jointnorm((mixed.fk-hard.fk)[unaffected]).max()/scale)
    max_rot = float(geo(mixed.local[unaffected], hard.local[unaffected]).max())
    assert max_fk < CFG["acceptance"]["offline_non_overlap_FK_BU_lt"]
    assert max_rot < CFG["acceptance"]["offline_non_overlap_rotation_deg_lt"]
    reencoded = encode(mixed, parents)
    recovered = decode(reencoded, parents, offsets)
    reencode_error = float(jointnorm((recovered.fk - mixed.fk)[:-1]).max()/scale)
    result = dict(group=tag, archive_pose_max_BU=pose_difference, historical_wrist_seam_max_BU=worst,
                  historical_non_seam_p95_BU=p95, historical_ratio=worst/p95,
                  offline_non_overlap_FK_max_BU=max_fk, offline_non_overlap_rotation_max_deg=max_rot,
                  reencoded_recovery_excluding_S370_FK_max_BU=reencode_error,
                  reencoded_recovery_S370_FK_max_BU=float(jointnorm((recovered.fk-mixed.fk)[-1]).max()/scale),
                  max_historical_hard_mask_residual=max(residues),
                  terminal_root_step_BU=float(jointnorm(hard.root[-1]-hard.root[-2])/scale),
                  window_root_XZ_shifts_BU=[(pose.root[0, [0, 2]]/scale).tolist() for pose in aligned])
    print(result, flush=True)
    if smoke:
        dump(RUN / "audit/offline_smoke.json", result)
        return None
    out.mkdir()
    save_motion(out, hard, rig, scale, model_features=features, ric=hard.ric,
                fk_reencoded_features=encode(hard, parents))
    dump(out / "status.json", result)
    out = RUN / "overlap_blend" / tag
    out.mkdir()
    save_motion(out, mixed, rig, scale, original_model_features=features,
                fk_reencoded_features=reencoded, reencoded_ric=recovered.ric)
    dump(out / "status.json", result)
    return compare_overlap(tag, raw, aligned, scale, names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("smoke", "formal"))
    args = p.parse_args()
    feature, mean, std, rig, valid, scale = historical.inputs()
    target = (feature - mean) / std
    if args.stage == "smoke":
        run_group(GROUPS[0], rig, scale, mean, std, target, smoke=True)
        return
    with (RUN / "inputs/frozen_tensor.npz").open("xb") as file:
        np.savez_compressed(file, features=feature, normalized=target, mean=mean, std=std, valid=valid,
                            names=rig["joint_names"], parents=rig["parents"], offsets=rig["tpos_offsets"], scale=scale)
    rows, velocity = [], []
    for tag in GROUPS:
        result, speed = run_group(tag, rig, scale, mean, std, target)
        rows.extend(result)
        velocity.extend(speed)
    write_csv(RUN / "audit/overlap_disagreement.csv", rows)
    write_csv(RUN / "audit/overlap_forward_velocity.csv", velocity)


if __name__ == "__main__":
    main()
