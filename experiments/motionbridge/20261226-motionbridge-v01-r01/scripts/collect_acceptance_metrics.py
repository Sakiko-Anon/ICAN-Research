"""Collect deterministic 3-video regression metrics, 3-backend GPU smoke comparison,
dense/sparse adapter dry-run audits, and render side-by-side keyframe preview contact sheet."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.backends.topx import TopXAdapter
from motionbridge.backends.unimate import UniMateAdapter
from motionbridge.geometry.rotations import quat_geodesic_deg
from motionbridge.io.bundle import (
    compute_bundle_sha256,
    load_condition_bundle,
    load_result_bundle,
)
from motionbridge.io.dancingbox import load_dancingbox_observation
from motionbridge.io.pose import load_mapping, load_proxy, load_skeleton
from motionbridge.kinematics.fk import check_bone_lengths
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.pipeline.run import evaluate_result_against_condition, load_run_config

REPO_ROOT = Path(__file__).resolve().parents[4]
EXP_DIR = REPO_ROOT / "experiments" / "motionbridge" / "20261226-motionbridge-v01-r01"
SIMPLE_EXP = REPO_ROOT / "experiments" / "mogen_comparison" / "20261220-simple-motion-comparison-r01"


def collect_deterministic_regression() -> list[dict]:
    skel = load_skeleton(REPO_ROOT / "configs" / "motionbridge" / "xbot52_rig.json")
    proxy = load_proxy(REPO_ROOT / "configs" / "motionbridge" / "simple_test_proxy.json")
    mapping = load_mapping(REPO_ROOT / "configs" / "motionbridge" / "simple_test_xbot52_mapping.json")
    exp_cfg = json.loads((SIMPLE_EXP / "config" / "experiment_config.json").read_text(encoding="utf-8"))
    stride = int(exp_cfg["sparse_keyframe_stride"])
    backend = DeterministicBackend()

    cases = [
        ("standing-lifting_arm", "standing", [32, 92]),
        ("standing-leg-knee", "standing", [36, 96]),
        ("tpose-arms", "tpose", [64, 124]),
    ]
    rows = []
    for vn, ref_pose, win60 in cases:
        obs = load_dancingbox_observation(SIMPLE_EXP / "mocap" / vn)
        cond_dense = build_motion_condition(
            obs,
            proxy,
            skel,
            mapping,
            policy={
                "mode": "dense",
                "target_fps": 30.0,
                "resampling_domain": "local_quat_slerp",
                "reference_pose": ref_pose,
                "root_policy": "reference_pose",
                "unobserved_limb_policy": "reference_pose",
            },
        )
        cond_sparse = build_motion_condition(
            obs,
            proxy,
            skel,
            mapping,
            policy={
                "mode": "sparse",
                "target_fps": 30.0,
                "resampling_domain": "local_quat_slerp",
                "reference_pose": ref_pose,
                "root_policy": "reference_pose",
                "unobserved_limb_policy": "reference_pose",
                "keyframes": {"stride": stride, "include_last": True, "window": win60},
            },
        )
        for tag, hist_name, cond, meth in [
            ("M5_direct_ik", "M5_direct_ik", cond_dense, "direct_ik"),
            ("M6_linear", "M6_linear", cond_sparse, "slerp"),
            ("M7_smooth", "M7_smooth", cond_sparse, "pchip"),
        ]:
            res = backend.generate(cond, build_initial_pose(cond, method=meth))
            hist = np.load(SIMPLE_EXP / "animations" / vn / hist_name / "motion.npz", allow_pickle=False)
            fk_rms = float(np.sqrt(np.mean(np.sum((res.global_positions_fk - hist["global_positions"]) ** 2, axis=-1))))
            fk_max = float(np.max(np.linalg.norm(res.global_positions_fk - hist["global_positions"], axis=-1)))
            rot_mean = float(np.mean(quat_geodesic_deg(res.local_rotations, hist["local_rotations"])))
            rot_max = float(np.max(quat_geodesic_deg(res.local_rotations, hist["local_rotations"])))
            bl = check_bone_lengths(res.global_positions_fk, skel)
            rows.append({
                "video": vn,
                "method": tag,
                "ref_pose": ref_pose,
                "frames": res.num_frames,
                "hist_dtype": str(hist["global_positions"].dtype),
                "fk_rms_bu": fk_rms,
                "fk_max_bu": fk_max,
                "rot_mean_deg": rot_mean,
                "rot_max_deg": rot_max,
                "bone_len_max_err_bu": bl["max_abs_err"],
                "pass_threshold": bool(fk_rms <= 1e-5 and rot_mean <= 1e-3 and bl["max_abs_err"] <= 1e-6),
            })

    (EXP_DIR / "metrics" / "deterministic_regression.json").write_text(
        json.dumps({"thresholds": {"fk_rms_bu": 1e-5, "rot_mean_deg": 1e-3, "bone_len_max_err_bu": 1e-6}, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    with (EXP_DIR / "metrics" / "deterministic_regression.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return rows


def collect_smoke_and_dry_runs() -> list[dict]:
    cond_dir = EXP_DIR / "runs" / "prepare" / "condition"
    cond = load_condition_bundle(cond_dir)
    cond_sha = compute_bundle_sha256(cond_dir)
    m5_win60 = np.load(SIMPLE_EXP / "animations" / "standing-lifting_arm" / "M5_direct_ik_win60" / "motion.npz", allow_pickle=False)

    smoke_rows = []
    for bname in ("deterministic", "unimate", "topx"):
        rdir = EXP_DIR / "runs" / bname
        rec = json.loads((rdir / "run_record.json").read_text(encoding="utf-8"))
        res = load_result_bundle(rdir / "result")
        ev = evaluate_result_against_condition(
            res,
            cond,
            reference_fk_pos=m5_win60["global_positions"],
            reference_local_rot=m5_win60["local_rotations"],
        )
        exp_audit = json.loads((rdir / "blender" / "export_audit.json").read_text(encoding="utf-8"))
        smoke_rows.append({
            "backend": bname,
            "condition_sha256": cond_sha,
            "result_sha256": rec["result_sha256"],
            "seed": rec["seed"],
            "elapsed_s": rec["elapsed_s"],
            "peak_vram_mb": rec["backend_config"].get("peak_vram_mb", 0.0),
            "kept_norm_max_err": rec["backend_mask_stats"].get("kept_norm_max_err"),
            "bone_length_max_err": ev["bone_length_max_err"],
            "fk_dir_err_mean_deg": ev["fk_dir_err_mean_deg"],
            "fk_dir_err_max_deg": ev["fk_dir_err_max_deg"],
            "locked_fk_pos_rms": ev["locked_fk_pos_rms"],
            "locked_rot_mean_deg": ev["locked_rot_mean_deg"],
            "inactive_limb_drift_rms": ev["inactive_limb_drift_rms"],
            "direct_minus_fk_rms": ev["direct_minus_fk_rms"],
            "vs_m5_proxy_fk_rms": ev["vs_reference_fk_rms"],
            "vs_m5_proxy_rot_mean_deg": ev["vs_reference_rot_mean_deg"],
            "blender_fk_err": exp_audit["fk_to_blender_max_err"],
            "blender_glb_err": exp_audit["glb_roundtrip_max_pos_err"],
            "blender_glb_rot_deg": exp_audit["glb_roundtrip_max_rot_deg"],
            "blender_pass": exp_audit["pass"],
        })

    (EXP_DIR / "metrics" / "backend_smoke_comparison.json").write_text(
        json.dumps({"condition_sha256": cond_sha, "rows": smoke_rows}, indent=2),
        encoding="utf-8",
    )
    with (EXP_DIR / "metrics" / "backend_smoke_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(smoke_rows[0].keys()))
        wr.writeheader()
        wr.writerows(smoke_rows)

    # Also save dense AND sparse adapter dry-run audits on real standing-lifting_arm win60
    cfg = load_run_config(REPO_ROOT / "configs" / "motionbridge" / "example_run.yaml")
    skel = load_skeleton(REPO_ROOT / "configs" / "motionbridge" / "xbot52_rig.json")
    proxy = load_proxy(REPO_ROOT / "configs" / "motionbridge" / "simple_test_proxy.json")
    mapping = load_mapping(REPO_ROOT / "configs" / "motionbridge" / "simple_test_xbot52_mapping.json")
    obs = load_dancingbox_observation(SIMPLE_EXP / "mocap" / "standing-lifting_arm")
    cond_sparse = build_motion_condition(
        obs,
        proxy,
        skel,
        mapping,
        policy={
            "mode": "sparse",
            "target_fps": 30.0,
            "resampling_domain": "local_quat_slerp",
            "reference_pose": "standing",
            "root_policy": "reference_pose",
            "unobserved_limb_policy": "unconstrained",
            "keyframes": {"stride": 8, "include_last": True, "window": [32, 92]},
            "window": [32, 92],
            "slice_to_window": True,
            "action_description": cfg["policy"]["action_description"],
        },
    )
    init_sparse = build_initial_pose(cond_sparse, method="pchip")
    uni_opts = {**cfg["backends"]["unimate"], "assets_root": str(REPO_ROOT)}
    topx_opts = {**cfg["backends"]["topx"], "assets_root": str(REPO_ROOT)}

    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}

    dry_runs = {
        "dense_win60": {
            "condition_mask_summary": cond.mask_summary(),
            "unimate": _strip(UniMateAdapter().prepare_inputs(cond, options=uni_opts)),
            "topx": _strip(TopXAdapter().prepare_inputs(cond, options=topx_opts)),
        },
        "sparse_stride8_win60": {
            "condition_mask_summary": cond_sparse.mask_summary(),
            "keyframe_ids": cond_sparse.keyframe_ids.tolist(),
            "unimate": _strip(UniMateAdapter().prepare_inputs(cond_sparse, initial_pose=init_sparse, options=uni_opts)),
            "topx": _strip(TopXAdapter().prepare_inputs(cond_sparse, initial_pose=init_sparse, options=topx_opts)),
        },
    }
    (EXP_DIR / "metrics" / "adapter_dry_run_audit.json").write_text(
        json.dumps(dry_runs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return smoke_rows


def build_contact_sheet() -> Path:
    from PIL import Image, ImageDraw

    backends = [
        ("Deterministic (IK/PCHIP)", "deterministic"),
        ("UniMate (HML-12, t_start=0.75)", "unimate"),
        ("TopX (KTJD-17, t_start=0.76)", "topx"),
    ]
    frames = [0, 20, 40, 59]
    tile_w, tile_h = 360, 360
    header_h = 38
    label_w = 220
    canvas = Image.new("RGB", (label_w + tile_w * len(frames), header_h + tile_h * len(backends)), (245, 245, 248))
    draw = ImageDraw.Draw(canvas)

    for ci, f_idx in enumerate(frames):
        x = label_w + ci * tile_w + 10
        draw.text((x, 12), f"win60 frame {f_idx:02d} (S={32 + f_idx}, t={(32 + f_idx)/30.0:.2f}s)", fill=(25, 25, 35))

    for ri, (title, bname) in enumerate(backends):
        y = header_h + ri * tile_h
        draw.text((12, y + tile_h // 2 - 10), title, fill=(25, 25, 35))
        for ci, f_idx in enumerate(frames):
            img_p = EXP_DIR / "runs" / bname / "blender" / f"preview_f{f_idx:03d}.png"
            im = Image.open(img_p).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (label_w + ci * tile_w, y))

    out_p = EXP_DIR / "previews" / "three_backends_keyframes.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, optimize=True)
    return out_p


def main() -> None:
    reg_rows = collect_deterministic_regression()
    smoke_rows = collect_smoke_and_dry_runs()
    sheet = build_contact_sheet()
    print(f"Regression rows: {len(reg_rows)}, all pass: {all(r['pass_threshold'] for r in reg_rows)}")
    for r in reg_rows:
        print(f"  {r['video']:22s} {r['method']:14s} fk_rms={r['fk_rms_bu']:.3e} rot={r['rot_mean_deg']:.3e} deg bl={r['bone_len_max_err_bu']:.2e}")
    print(f"Smoke rows: {len(smoke_rows)}, contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
