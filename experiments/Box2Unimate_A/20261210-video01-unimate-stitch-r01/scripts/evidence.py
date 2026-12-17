
"""Collect read-only baseline evidence and input/output provenance."""
import argparse
import json

import numpy as np

from context import BOX, CFG, GROUPS, HISTORY, LAYOUT, ROOT, RUN, VIDEO, digest, dump, historical, load_window
from offline import write_csv
from window_stitch import aligned_windows, decode


def norm(x):
    return np.linalg.norm(x, axis=-1)


def index(files, root):
    return {x.relative_to(root).as_posix(): dict(bytes=x.stat().st_size, sha256=digest(x))
            for x in sorted(set(files))}


def frozen_inputs():
    seeds = [BOX / tag for tag in GROUPS]
    inputs = [BOX / "sample_52.py", BOX / "export.py", BOX / "comparison_proxy.npz",
              BOX / "input_contract.json", BOX / "rig52/cond.npy", BOX / "rig52/XBot52.glb",
              BOX / "quality_metrics.json", BOX / "ric_fk_diagnostics.json",
              HISTORY / "manifest.json", HISTORY / "inputs/frame_mapping.csv",
              HISTORY / "comparison/keyframes/source_labels.csv", VIDEO,
              historical.P / "native_delivery_reviewed/xbot_motion_features.npz",
              historical.P / "delivery_reviewed/xbot_ik_condition.npz",
              historical.P / "delivery_reviewed/source_mapping_30fps.csv",
              historical.P.parents[1] / "bbox/bboxs_clean.npy",
              historical.P.parents[1] / "bbox/bbox_validity.csv",
              historical.E / "config.json", historical.E / "dataset_stats.npy",
              historical.E / "checkpoints/checkpoint_step_150000.pt",
              historical.U / "unimate/utils/motion_utils.py",
              historical.U / "unimate/utils/rotation_conversions.py",
              historical.U / "unimate/inference/generate.py",
              historical.U / "unimate/inference/motion_inbetweening.py"]
    for folder in seeds:
        inputs += [folder / name for name in ("motion.npz", "motion.glb", "motion.fbx",
                   "readback_glb.npz", "readback_fbx.npz", "status.json", "export_verification.json")]
        inputs += list(folder.glob("window_*.npz"))
    for folder in (BOX / "fixed_ik", BOX / "linear_fixed_ik"):
        inputs += [folder / name for name in ("motion.npz", "readback_glb.npz", "export_verification.json")]
    data = index(inputs, ROOT)
    checkpoint = (historical.E / "checkpoints/checkpoint_step_150000.pt").relative_to(ROOT).as_posix()
    assert data[checkpoint]["sha256"] == CFG["checkpoint_sha256"]
    former = json.loads((BOX / "input_contract.json").read_text())
    matches = {relative: data[relative]["sha256"] == item["sha256"]
               for relative, item in former["assets"].items() if relative in data}
    assert matches and all(matches.values()), matches
    dump(RUN / "inputs/source_manifest.json", {"directory": str(ROOT), "files": data,
                                               "historical_verified_matches": matches})
    print("Inputs indexed",len(data),"historical hash matches",len(matches))


def audit():
    f, _, _, rig, valid, scale = historical.inputs()
    p, offsets = rig["parents"], rig["tpos_offsets"]
    ref = decode(f, p, offsets)
    with np.load(BOX / "comparison_proxy.npz") as z:
        proxy = z["wrist_proxy"]
    names = rig["joint_names"]
    wrist = names.index("mixamorig:LeftHand")
    elbows = [names.index("mixamorig:"+x) for x in ("LeftForeArm","RightForeArm")]
    rows, cuts = [], []
    for group in GROUPS:
        windows = [load_window(group, lo)[0] for lo in LAYOUT.starts]
        hard = decode(LAYOUT.splice(windows), p, offsets)
        poses = aligned_windows(windows, hard, LAYOUT, p, offsets)
        for idx, lo in enumerate(LAYOUT.starts[1:]):
            a,b = poses[idx:idx+2]
            first = lo-LAYOUT.starts[idx]
            L = LAYOUT.overlap
            for k in range(L):
                S = lo+k
                for label, pose, j in (("previous",a,first+k),("next",b,k)):
                    rows.append(dict(group=group, next_start=lo, S=S, window=label, reviewed_valid=bool(valid[S]),
                                     FK_wrist_proxy_BU=norm(pose.fk[j,wrist]-proxy[S])/scale,
                                     RIC_wrist_proxy_BU=norm(pose.ric[j,wrist]-proxy[S])/scale,
                                     root_relative_FK_wrist_proxy_BU=norm(
                                         (pose.fk[j,wrist]-pose.root[j])-(proxy[S]-ref.root[S]))/scale,
                                     FK_RIC_wrist_BU=norm(pose.fk[j,wrist]-pose.ric[j,wrist])/scale,
                                     elbow_vs_IK_max_BU=norm(pose.fk[j,elbows]-ref.fk[S,elbows]).max()/scale))
            i = first + L - 1
            B_same = b.fk[L-1,wrist] - a.fk[i,wrist]
            B_delta = b.fk[L,wrist] - b.fk[L-1,wrist]
            actual = hard.fk[lo+L,wrist] - hard.fk[lo+L-1,wrist]
            np.testing.assert_allclose(B_same+B_delta, actual, rtol=0, atol=1e-12)
            cuts.append(dict(group=group, S=lo+L, previous_same_S=lo+L-1,
                             same_S_window_wrist_disagreement_BU=norm(B_same)/scale,
                             next_window_actual_internal_step_BU=norm(B_delta)/scale,
                             hard_cut_actual_step_BU=norm(actual)/scale,
                             residual_BU=norm(B_same+B_delta-actual)/scale))
    write_csv(RUN / "audit/window_internal_condition.csv", rows)
    write_csv(RUN / "audit/hard_cut_decomposition.csv", cuts)
    verification = {}
    sample_rows = []
    for method in ("overlap_blend","conditioned_sliding"):
        for group in GROUPS:
            path = RUN / method / group
            verification[f"{method}/{group}"] = json.loads((path/"export_verification.json").read_text())
            if method == "conditioned_sliding":
                for lo in LAYOUT.starts[1:]:
                    sample_rows.append(json.loads((path/f"window_{lo:03d}.json").read_text()))
    # Multi-value channel evidence and per-index arrays stay with the raw windows.
    for row in sample_rows:
        row["conflict_physical_abs_by_channel"] = json.dumps(row["conflict_physical_abs_by_channel"])
    write_csv(RUN / "audit/sampler_conditions.csv", sample_rows)
    dump(RUN / "audit/export_verification.json",verification)
    print("Audit rows",len(rows),"cut decompositions",len(cuts),"sampler windows",len(sample_rows))


def verify_inputs():
    recorded = json.loads((RUN / "inputs/source_manifest.json").read_text())["files"]
    failed = [relative for relative,item in recorded.items()
              if (ROOT / relative).stat().st_size != item["bytes"]
              or digest(ROOT / relative) != item["sha256"]]
    dump(RUN / "audit/input_integrity.json",
         {"inputs":len(recorded), "matches":len(recorded)-len(failed), "mismatches":failed})
    assert not failed, failed
    print("Input hashes match",len(recorded))


def manifest():
    files = [p for p in RUN.rglob("*") if p.is_file() and "cache" not in p.relative_to(RUN).parts
             and p.name not in ("manifest.json","manifest.log")]
    outputs = index(files,RUN)
    dump(RUN / "manifest.json", {"experiment":CFG["experiment"], "baseline":CFG["baseline"],
                                  "code_sha":CFG["code_sha"],"upstream_sha":CFG["upstream_sha"],
                                  "inputs_index":"inputs/source_manifest.json",
                                  "outputs":outputs, "file_count":len(outputs),
                                  "bytes":sum(x["bytes"] for x in outputs.values())})
    assert all(digest(RUN / name) == data["sha256"] for name,data in outputs.items())
    print("Manifest verified",len(outputs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("inputs","audit","verify-inputs","manifest"))
    stage = p.parse_args().stage
    {"inputs": frozen_inputs, "audit": audit, "verify-inputs": verify_inputs, "manifest": manifest}[stage]()


if __name__ == "__main__":
    main()

