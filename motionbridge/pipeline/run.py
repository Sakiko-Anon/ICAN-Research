"""End-to-end config runner, metrics auditing, and reproducible run metadata helpers."""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from motionbridge.backends import get_backend
from motionbridge.backends._subprocess_bridge import resolve_asset_path
from motionbridge.export.motion_npz import export_motion_npz
from motionbridge.geometry.rotations import quat_geodesic_deg, unit
from motionbridge.io.bundle import (
    compute_bundle_sha256,
    load_condition_bundle,
    load_initial_pose_bundle,
    load_result_bundle,
    save_condition_bundle,
    save_initial_pose_bundle,
    save_observation_bundle,
    save_result_bundle,
)
from motionbridge.io.pose import load_observation, load_proxy, load_skeleton
from motionbridge.kinematics.fk import check_bone_lengths
from motionbridge.mapping.report import resolve_config
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.result import MotionResult


def load_run_config(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return dict(yaml.safe_load(text))
    return dict(json.loads(text))


def get_git_audit_info(repo_root: Optional[Path | str] = None) -> dict[str, Any]:
    root = str(repo_root or Path.cwd())
    try:
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", root, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL)
        dirty_lines = [ln for ln in status.splitlines() if ln.strip()]
        return {"git_sha": sha, "worktree_dirty": len(dirty_lines) > 0, "dirty_file_count": len(dirty_lines)}
    except Exception:
        return {"git_sha": "unknown", "worktree_dirty": None, "dirty_file_count": None}


def evaluate_result_against_condition(
    result: MotionResult,
    condition: MotionCondition,
    *,
    reference_fk_pos: Optional[np.ndarray] = None,
    reference_local_rot: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute unified audit metrics (bone lengths, locked residuals, direction error, inactive drift, Direct-FK gap)."""
    skel = condition.skeleton
    T = min(result.num_frames, condition.num_frames)
    pos_fk = result.global_positions_fk[:T]
    lrot = result.local_rotations[:T]

    bl = check_bone_lengths(pos_fk, skel)

    # 1. Direction consistency on masked edges (actual FK bone vectors vs observed bone_directions!)
    dir_errs = []
    for e in range(condition.num_edges):
        p_j = int(condition.edge_parents[e])
        c_j = int(condition.edge_children[e])
        for t in range(T):
            if condition.dir_mask[t, e] and np.all(np.isfinite(condition.bone_directions[t, e])):
                v_pred = unit(pos_fk[t, c_j] - pos_fk[t, p_j])
                v_obs = unit(condition.bone_directions[t, e])
                dot = float(np.clip(np.dot(v_pred, v_obs), -1.0, 1.0))
                ang = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(v_pred, v_obs)), dot)))
                dir_errs.append(ang)
    dir_err_mean = float(np.mean(dir_errs)) if dir_errs else None
    dir_err_max = float(np.max(dir_errs)) if dir_errs else None

    # 2. Locked position & rotation residuals against condition
    pm = condition.pos_mask[:T]
    rm = condition.rot_mask[:T]
    pos_res_rms = (
        float(np.sqrt(np.mean(np.sum((pos_fk[pm] - condition.positions[:T][pm]) ** 2, axis=-1))))
        if np.any(pm)
        else None
    )
    rot_res_deg = (
        float(np.mean(quat_geodesic_deg(lrot[rm], condition.local_rotations[:T][rm])))
        if np.any(rm)
        else None
    )

    # 3. Inactive / non-driven limb drift (excludes driven joints AND their kinematic descendants such as fingers!)
    driven_ids = set(condition.mapping_ref.get("driven_pos_joint_ids") or []) | set(
        condition.mapping_ref.get("driven_rot_joint_ids") or []
    )
    driven_idxs = {skel.joint_index(jid) for jid in driven_ids if skel.has_joint(jid)}
    # Propagate to descendants of driven joints (e.g. hand -> fingers)
    active_subtree = set(driven_idxs)
    for j in skel.topological_order():
        p = int(skel.parents[j])
        if p >= 0 and p in active_subtree:
            active_subtree.add(j)
    non_driven = [
        j for j in range(skel.num_joints)
        if j != skel.root_idx and j not in active_subtree
    ]
    if non_driven and "reference_local_rotations" in condition.metadata and "reference_root_position" in condition.metadata:
        from motionbridge.kinematics.fk import forward_kinematics

        ref_q = np.asarray(condition.metadata["reference_local_rotations"], dtype=np.float64)
        ref_r = np.asarray(condition.metadata["reference_root_position"], dtype=np.float64)
        ref_gpos_1, _ = forward_kinematics(ref_q[None], ref_r[None], skel)
        ref_rel = ref_gpos_1[0, non_driven] - ref_gpos_1[0, skel.root_idx : skel.root_idx + 1]
        fk_rel = pos_fk[:, non_driven] - pos_fk[:, skel.root_idx : skel.root_idx + 1]
        inactive_drift_rms = float(np.sqrt(np.mean(np.sum((fk_rel - ref_rel[None]) ** 2, axis=-1))))
    else:
        inactive_drift_rms = None

    # 4. Direct vs FK discrepancy (when backend provides global_positions_direct)
    direct_minus_fk_rms = None
    if result.global_positions_direct is not None:
        direct_minus_fk_rms = float(
            np.sqrt(np.mean(np.sum((result.global_positions_direct[:T] - pos_fk) ** 2, axis=-1)))
        )

    # 5. Optional comparison against a proxy/historical reference trajectory
    ref_fk_rms = None
    ref_rot_deg = None
    if reference_fk_pos is not None:
        ref_fk_rms = float(np.sqrt(np.mean(np.sum((pos_fk - reference_fk_pos[:T]) ** 2, axis=-1))))
    if reference_local_rot is not None:
        ref_rot_deg = float(np.mean(quat_geodesic_deg(lrot, reference_local_rot[:T])))

    # 6. Timeline & finiteness audit
    finite_ok = bool(
        np.all(np.isfinite(pos_fk))
        and np.all(np.isfinite(lrot))
        and np.all(np.isfinite(result.root_positions[:T]))
    )
    fps_ok = abs(float(result.fps) - float(condition.fps)) < 1e-6
    ts_ok = bool(np.allclose(result.timestamps[:T], condition.timestamps[:T], atol=1e-6))

    return {
        "backend": result.backend_name,
        "num_frames": int(T),
        "fps": float(result.fps),
        "finite_ok": finite_ok,
        "fps_match": fps_ok,
        "timestamps_match": ts_ok,
        "bone_length_max_err": bl["max_abs_err"],
        "bone_length_rms_err": bl["rms_err"],
        "fk_dir_err_mean_deg": round(dir_err_mean, 4) if dir_err_mean is not None else None,
        "fk_dir_err_max_deg": round(dir_err_max, 4) if dir_err_max is not None else None,
        "locked_fk_pos_rms": round(pos_res_rms, 6) if pos_res_rms is not None else None,
        "locked_rot_mean_deg": round(rot_res_deg, 4) if rot_res_deg is not None else None,
        "inactive_limb_drift_rms": round(inactive_drift_rms, 6) if inactive_drift_rms is not None else None,
        "direct_minus_fk_rms": round(direct_minus_fk_rms, 6) if direct_minus_fk_rms is not None else None,
        "vs_reference_fk_rms": round(ref_fk_rms, 6) if ref_fk_rms is not None else None,
        "vs_reference_rot_mean_deg": round(ref_rot_deg, 4) if ref_rot_deg is not None else None,
    }


def prepare_from_config(cfg: dict[str, Any], out_dir: Path | str, *, assets_root: Optional[Path | str] = None) -> dict[str, Any]:
    """Run Observation -> Mapping -> MotionCondition -> MotionInitialPose and save bundles."""
    root = Path(assets_root or cfg.get("assets_root") or Path.cwd()).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    inp = cfg["input"]
    obs = load_observation(
        resolve_asset_path(inp["path"], root),
        source_type=inp.get("source_type", "dancingbox"),
        config=inp,
    )
    proxy = load_proxy(resolve_asset_path(cfg["proxy"], root))
    target = load_skeleton(resolve_asset_path(cfg["target"], root))
    mapping = resolve_config(cfg, root, proxy, target, out)
    if inp.get("aliases"):
        aliases = load_run_config(root / inp["aliases"])
        obs.part_ids = [aliases[k] for k in obs.part_ids]

    obs_dir = save_observation_bundle(obs, out / "observation")
    obs_sha = compute_bundle_sha256(obs_dir)

    cond = build_motion_condition(obs, proxy, target, mapping, cfg.get("policy") or {})
    cond.source_observation_ref["observation_bundle_sha256"] = obs_sha
    cond_dir = save_condition_bundle(cond, out / "condition")
    cond_sha = compute_bundle_sha256(cond_dir)

    init_method = str((cfg.get("initial_pose") or {}).get("method", "pchip"))
    init = build_initial_pose(cond, method=init_method, condition_sha256=cond_sha)
    init_dir = save_initial_pose_bundle(init, out / "initial_pose")
    init_sha = compute_bundle_sha256(init_dir)

    audit = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": get_git_audit_info(root),
        "observation_dir": str(obs_dir),
        "observation_sha256": obs_sha,
        "condition_dir": str(cond_dir),
        "condition_sha256": cond_sha,
        "initial_pose_dir": str(init_dir),
        "initial_pose_sha256": init_sha,
        "observation_summary": obs.summary(),
        "condition_mask_summary": cond.mask_summary(),
    }
    (out / "prepare_manifest.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def generate_from_bundles(
    condition_dir: Path | str,
    backend_name: str,
    out_dir: Path | str,
    *,
    initial_pose_dir: Optional[Path | str] = None,
    backend_options: Optional[dict[str, Any]] = None,
    assets_root: Optional[Path | str] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run any MotionBridge backend on a saved MotionCondition bundle and save MotionResult + motion.npz."""
    cdir = Path(condition_dir).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    cond = load_condition_bundle(cdir)
    cond_sha = compute_bundle_sha256(cdir)

    init = None
    init_sha = ""
    if initial_pose_dir is not None:
        idir = Path(initial_pose_dir).resolve()
        init = load_initial_pose_bundle(idir)
        init_sha = compute_bundle_sha256(idir)
    elif (cdir.parent / "initial_pose" / "metadata.json").is_file():
        idir = cdir.parent / "initial_pose"
        init = load_initial_pose_bundle(idir)
        init_sha = compute_bundle_sha256(idir)

    opts = dict(backend_options or {})
    if assets_root is not None:
        opts["assets_root"] = str(Path(assets_root).resolve())

    backend = get_backend(backend_name)
    prep = backend.prepare_inputs(cond, initial_pose=init, options=opts)
    # Strip raw numpy mask before JSON dump
    prep_json = {k: v for k, v in prep.items() if not isinstance(v, np.ndarray)}
    (out / "backend_dry_run.json").write_text(json.dumps(prep_json, indent=2, ensure_ascii=False), encoding="utf-8")

    if dry_run:
        return {"dry_run": True, "backend": backend_name, "prepare": prep_json}

    res = backend.generate(cond, initial_pose=init, options=opts)
    res.condition_ref["condition_bundle_dir"] = str(cdir)
    res.condition_ref["condition_sha256"] = cond_sha
    if init_sha:
        res.initial_pose_ref["initial_pose_sha256"] = init_sha

    res_dir = save_result_bundle(res, out / "result")
    res_sha = compute_bundle_sha256(res_dir)
    npz_path = export_motion_npz(res, out / "motion.npz")
    metrics = evaluate_result_against_condition(res, cond)

    run_record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": get_git_audit_info(assets_root),
        "backend": backend_name,
        "condition_dir": str(cdir),
        "condition_sha256": cond_sha,
        "initial_pose_sha256": init_sha,
        "result_dir": str(res_dir),
        "result_sha256": res_sha,
        "motion_npz": str(npz_path),
        "elapsed_s": res.elapsed_s,
        "seed": res.seed,
        "warnings": res.warnings,
        "metrics": metrics,
        "backend_config": res.backend_config,
        "backend_mask_stats": res.backend_mask_stats,
    }
    (out / "run_record.json").write_text(json.dumps(run_record, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_record


def verify_run_dir(run_dir: Path | str) -> dict[str, Any]:
    """Verify a MotionBridge run directory: schema validation, finiteness, bone lengths, and condition consistency."""
    rdir = Path(run_dir).resolve()
    res_dir = rdir / "result" if (rdir / "result" / "metadata.json").is_file() else rdir
    res = load_result_bundle(res_dir)
    bl = check_bone_lengths(res.global_positions_fk, res.skeleton)
    rec_path = rdir / "run_record.json"
    cond_metrics = None
    if rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        cdir = rec.get("condition_dir")
        if cdir and Path(cdir).is_dir():
            cond = load_condition_bundle(cdir)
            cond_metrics = evaluate_result_against_condition(res, cond)

    checks = {
        "result_dir": str(res_dir),
        "backend": res.backend_name,
        "num_frames": res.num_frames,
        "num_joints": res.num_joints,
        "fps": res.fps,
        "finite": bool(np.all(np.isfinite(res.global_positions_fk)) and np.all(np.isfinite(res.local_rotations))),
        "bone_length_max_err": bl["max_abs_err"],
        "bone_length_pass": bool(bl["max_abs_err"] <= 1e-6),
        "has_motion_npz": bool((rdir / "motion.npz").is_file()),
        "has_export_audit": bool((rdir / "export_audit.json").is_file()),
        "condition_metrics": cond_metrics,
        "warnings": res.warnings,
    }
    checks["pass"] = bool(checks["finite"] and checks["bone_length_pass"])
    return checks
