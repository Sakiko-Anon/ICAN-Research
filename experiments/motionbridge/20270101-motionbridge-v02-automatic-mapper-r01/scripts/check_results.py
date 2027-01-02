"""Check archived results without touching the original generation directories."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from freeze import R, C, save
from motionbridge.geometry.rotations import quat_geodesic_deg
from motionbridge.io.bundle import (
    load_condition_bundle,
    load_result_bundle,
    compute_bundle_sha256,
)
from motionbridge.kinematics.fk import (
    forward_kinematics,
    local_to_world_rest_delta,
    world_rest_delta_to_local,
)
from motionbridge.pipeline.run import load_run_config
from smoke import table


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    data = read(R / "metrics/mapping_summary.json")
    hold = data["groups"]["holdout_anonymous"]
    all_cases = hold["all"]
    assert (
        all_cases["precision"] >= 0.95
        and all_cases["recall"] >= 0.85
        and all_cases["chain_accuracy"] >= 0.9
    )
    assert all(
        v["recall"] >= 0.75
        and v["sided_errors"] == 0
        and v["legality"] == v["sign_accuracy"] == 1
        for v in hold.values()
    )
    assert data["negative"] == data["safe"] and all(
        a == b for a, b in data["invariance"].values()
    )
    legacy = list(csv.DictReader((R / "metrics/legacy_regression.csv").open()))
    assert len(legacy) == 9 and all(r["passed"] == "True" for r in legacy)
    rows = []
    files = []
    for folder in sorted((R / "runs").iterdir()):
        cfg = load_run_config(C / "auto_examples" / (folder.name + ".yaml"))
        files.extend(
            [
                Path(cfg["export"]["rig_asset"]),
                Path(cfg["target"]),
                Path(cfg["proxy"]),
                Path(cfg["mapping"]["registration"]),
            ]
        )
        for key in [
            "rig_cache_npz",
            "joint_sem_npy",
            "text_emb_npy",
            "checkpoint_path",
        ]:
            if key in cfg["backends"].get("topx", {}):
                files.append(Path(cfg["backends"]["topx"][key]))
        cond = load_condition_bundle(folder / "prep/condition")
        if folder.name == "gap":
            assert not cond.dir_mask[19:36, 1].any()
            assert not cond.pos_mask[19:36, cond.edge_children[1]].any()
            assert not cond.rot_mask[19:36, cond.edge_parents[1]].any()
        if folder.name == "extra":
            assert (
                cond.num_edges == 8
                and cond.mapping_ref["automatic"]["status"] == "PARTIAL"
            )
        for rec_path in sorted(folder.glob("*/run_record.json")):
            rec = read(rec_path)
            assert rec["condition_sha256"] == compute_bundle_sha256(
                folder / "prep/condition"
            )
            assert rec["initial_pose_sha256"] == compute_bundle_sha256(
                folder / "prep/initial_pose"
            )
            assert rec["result_sha256"] == compute_bundle_sha256(
                rec_path.parent / "result"
            )
            m = rec["metrics"]
            assert (
                m["finite_ok"]
                and m["fps_match"]
                and m["timestamps_match"]
                and m["bone_length_max_err"] <= 1e-6
            )
            res = load_result_bundle(rec_path.parent / "result")
            s = res.skeleton
            fk, _ = forward_kinematics(res.local_rotations, res.root_positions, s)
            local = world_rest_delta_to_local(
                local_to_world_rest_delta(res.local_rotations, s), s
            )
            delta = float(np.max(quat_geodesic_deg(local, res.local_rotations)))
            err = float(np.max(np.linalg.norm(fk - res.global_positions_fk, axis=-1)))
            assert err < 1e-6 and delta < 1e-4
            rows.append(
                {
                    "case": folder.name,
                    "backend": rec["backend"],
                    "rest_delta_max_deg": delta,
                    "fk_recompute_max": err,
                    "frames": cond.num_frames,
                    "edges": cond.num_edges,
                    "visible_directions": int(cond.dir_mask.sum()),
                    "twist_observed": int(cond.twist_observable.sum()),
                }
            )
    assert len(rows) == 9
    table("fk_checks.csv", rows)
    for name in ["bird_topx02", "bird_deterministic", "quadruped", "humanoid"]:
        folder = R / "outputs" / name
        record = read(folder / "export_audit.json")
        assert record["pass"] and record["frames"] == 60
        for suffix in ["blend", "glb", "fbx"]:
            assert (folder / ("animation." + suffix)).stat().st_size > 0
    files.append(
        Path(
            "unimate/UniMate_Local/UniMate/assets/examples/unitree_go2/unitree_go2.glb"
        )
    )
    save(
        R / "inputs/resolved_assets.json",
        {
            f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(set(files))
        },
    )
    print(
        "PASS: holdout, rejection, invariance, nine legacy comparisons, nine backend results, four Blender exports"
    )


if __name__ == "__main__":
    main()
