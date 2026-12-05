"""Window-local linear position baseline on the formal Sparse anchors."""


import numpy as np

from external_inference import sha256, write_json


def linear_baseline(root, out, windows, features, names):
    from m2_ik import two_bone_ik

    base = out / "linear_baseline"
    base.mkdir()
    m3 = root / "intermediate/m3"
    shoulder, elbow, wrist = [names.index(joint) for joint in ("Shoulder_L", "Elbow_L", "Wrist_L")]
    with np.load(m3 / "canonical_motion.npz", allow_pickle=False) as canonical:
        positions = canonical["global_positions"][:len(features)]
        offsets = canonical["offsets"]
    upper, forearm = np.linalg.norm(offsets[[elbow, wrist]], axis=1)
    with np.load(root / "intermediate/m2/ik_motion.npz", allow_pickle=False) as m2:
        np.testing.assert_allclose([upper, forearm], np.linalg.norm(m2["offsets"][[elbow, wrist]], axis=1),
                                   rtol=0, atol=1e-7)

    entries = []
    for window in windows:
        if window["mode"] != "sparse":
            continue
        frames = np.arange(window["start"], window["end"] + 1)
        keys = np.array(window["constraints"][1]["feature_frames"])
        folder = base / f"window_{window['window']:02d}"
        folder.mkdir()
        target = np.stack([np.interp(frames, keys, axis) for axis in positions[keys, wrist].T], axis=1)
        pose = positions[frames].copy()
        clamped = np.zeros(len(frames), dtype=bool)
        reach_error = np.zeros(len(frames))
        previous = None
        for i, (anchor, goal) in enumerate(zip(pose[:, shoulder], target)):
            pole = anchor + np.array([0.0, -0.15, -0.6])
            if previous is not None:
                pole = 0.4 * pole + 0.6 * previous
            bend, endpoint, clamped[i], reach_error[i] = two_bone_ik(
                anchor, goal, upper, forearm, pole, previous,
            )
            pose[i, elbow] = previous = bend
            pose[i, wrist] = endpoint
        lengths = np.linalg.norm(pose[:, [elbow, wrist]] - pose[:, [shoulder, elbow]], axis=-1)
        bone_error = float(np.max(np.abs(lengths - [upper, forearm])))
        key_error = float(np.max(np.linalg.norm(pose[keys - frames[0], wrist] - positions[keys, wrist], axis=1)))
        if not np.isfinite(pose).all() or bone_error > 1e-7 or key_error > 2e-4:
            raise ValueError(f"Linear baseline validation failed for window {window['window']}")
        file = folder / "positions.npz"
        np.savez_compressed(file, feature_frames=frames, keyframes=keys,
                            global_positions=pose, joint_names=np.array(names),
                            wrist_linear_target=target, clamped=clamped, reach_error=reach_error,
                            observed_wrist_keyframe_positions=positions[keys, wrist])
        entry = dict(window=window["window"], start=int(frames[0]), end=int(frames[-1]),
                     keyframes=keys.tolist(), sparse_mask_hash=window["hashes"]["keep_mask"],
                     clamped_frames=int(clamped.sum()), bone_abs_max=bone_error,
                     keyframe_wrist_distance_max=key_error,
                     target_projection_distance_max=float(np.linalg.norm(pose[:, wrist] - target, axis=1).max()),
                     file=str(file.relative_to(root)), sha256=sha256(file))
        write_json(folder / "baseline.json", entry)
        entries.append(entry)
    result = dict(status="PASS", upper_arm_length=float(upper), forearm_length=float(forearm),
                  windows=entries)
    write_json(base / "summary.json", result)
    return result
