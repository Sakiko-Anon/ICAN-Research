"""Run from repository root after the two bird pilot jobs."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from freeze import C, H, R, save

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.geometry.rotations import quat_geodesic_deg
from motionbridge.io.dancingbox import load_dancingbox_observation
from motionbridge.io.pose import load_mapping, load_proxy, load_skeleton
from motionbridge.kinematics.fk import check_bone_lengths
from motionbridge.mapping.report import resolve_config
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.pipeline.run import (
    generate_from_bundles,
    load_run_config,
    prepare_from_config,
    verify_run_dir,
)


def table(filename, rows):
    with (R / "metrics" / filename).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def legacy():
    proxy = load_proxy(C / "simple_test_proxy.json")
    manual = load_mapping(C / "simple_test_xbot52_mapping.json")
    cfg = load_run_config(C / "auto_examples/humanoid.yaml")
    rig = load_skeleton(cfg["target"])
    new = load_proxy(cfg["proxy"])
    aliases = json.loads((R / "inputs/aliases.json").read_text())
    auto = resolve_config(cfg, Path.cwd(), new, rig)
    rows = []
    for video, window in [
        ("standing-lifting_arm", [32, 92]),
        ("standing-leg-knee", [36, 96]),
        ("tpose-arms", [64, 124]),
    ]:
        old = load_dancingbox_observation(H / video)
        obs = load_dancingbox_observation(H / video)
        obs.part_ids = [aliases[x] for x in old.part_ids]
        for method in ["direct_ik", "slerp", "pchip"]:
            policy = {
                "mode": "dense" if method == "direct_ik" else "sparse",
                "target_fps": 30,
                "reference_pose": "tpose" if video.startswith("tpose") else "standing",
                "root_policy": "reference_pose",
                "unobserved_limb_policy": "reference_pose",
                "keyframes": {"stride": 8, "include_last": True, "window": window},
                "lock_derived_positions": True,
                "assume_neutral_twist_for_lock": True,
            }
            ca = build_motion_condition(old, proxy, rig, manual, policy)
            cb = build_motion_condition(obs, new, rig, auto, policy)
            eq = ca.edge_ids == cb.edge_ids and all(
                np.array_equal(getattr(ca, k), getattr(cb, k))
                for k in [
                    "timestamps",
                    "rot_mask",
                    "pos_mask",
                    "dir_mask",
                    "keyframe_ids",
                    "root_pos_mask",
                    "root_rot_mask",
                ]
            )
            for k, m in [
                ("local_rotations", "rot_mask"),
                ("positions", "pos_mask"),
                ("bone_directions", "dir_mask"),
                ("root_positions", "root_pos_mask"),
                ("root_rotations", "root_rot_mask"),
            ]:
                eq = eq and np.allclose(
                    getattr(ca, k)[getattr(ca, m)], getattr(cb, k)[getattr(cb, m)]
                )
            a, b = [
                DeterministicBackend().generate(c, build_initial_pose(c, method=method))
                for c in [ca, cb]
            ]
            err = np.sqrt(
                np.mean(
                    np.sum(
                        (a.global_positions_fk - b.global_positions_fk) ** 2, axis=-1
                    )
                )
            )
            rot = quat_geodesic_deg(a.local_rotations, b.local_rotations).mean()
            bone = check_bone_lengths(b.global_positions_fk, rig)["max_abs_err"]
            rows.append(
                {
                    "video": video,
                    "method": method,
                    "frames": b.num_frames,
                    "condition_equal": eq,
                    "fk_rms": err,
                    "rot_deg": rot,
                    "bone_max": bone,
                    "passed": eq and err <= 1e-5 and rot <= 1e-3 and bone <= 1e-6,
                }
            )
    table("legacy_regression.csv", rows)
    print(rows, flush=True)


def smoke():
    records = []
    for name in ["avian", "left", "right", "gap", "quadruped", "humanoid"]:
        folder = R / "runs" / name
        path = C / "auto_examples" / (name + ".yaml")
        cfg = load_run_config(path)
        prep = folder / "prep"
        if not (prep / "prepare_manifest.json").exists():
            prepare_from_config(cfg, prep)
        jobs = ["deterministic"]
        if name in ["avian", "humanoid"]:
            jobs.append("topx02" if name == "avian" else "topx")
        for job in jobs + (["unimate_dry", "topx_dry"] if name == "humanoid" else []):
            backend = job.split("_")[0].rstrip("02")
            out = folder / job
            dry = job.endswith("dry")
            print(name, job, flush=True)
            if not (out / "run_record.json").exists():
                rec = generate_from_bundles(
                    prep / "condition",
                    backend,
                    out,
                    backend_options=cfg["backends"][backend],
                    dry_run=dry,
                )
            if dry:
                continue
            rec = json.loads((out / "run_record.json").read_text())
            audit = verify_run_dir(out)
            save(out / "verify.json", audit)
            records.append(
                dict(
                    case=name,
                    sha=rec["condition_sha256"],
                    elapsed=rec["elapsed_s"],
                    verified=audit["pass"],
                    **rec["metrics"],
                )
            )
            table("backend_smoke.csv", records)
            if name in ["quadruped", "humanoid"] and job == "deterministic":
                dest = R / "outputs" / name
                if not (dest / "export_audit.json").exists():
                    with (R / "logs" / ("export_" + name + ".txt")).open("w") as log:
                        rc = subprocess.call(
                            [
                                sys.executable,
                                "-m",
                                "motionbridge.cli",
                                "export",
                                "--config",
                                str(path),
                                "--run",
                                str(out),
                                "--out",
                                str(dest),
                                "--render-preview",
                            ],
                            stdout=log,
                            stderr=log,
                        )
                    print("export", name, rc, flush=True)


if __name__ == "__main__":
    if "legacy" in sys.argv:
        legacy()
    if "smoke" in sys.argv:
        smoke()
