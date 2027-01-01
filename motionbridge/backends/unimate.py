"""UniMate (HML-12) backend adapter with dynamic parent->child slot mapping and zero-leakage ICPlan refinement."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from motionbridge.backends._subprocess_bridge import resolve_asset_path, run_worker_module
from motionbridge.backends.base import BackendCapabilities, MotionBackend
from motionbridge.io.bundle import (
    load_result_bundle,
    save_condition_bundle,
    save_initial_pose_bundle,
)
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.result import MotionInitialPose, MotionResult
from motionbridge.schema.validation import ValidationError, validate_condition, validate_result

UNIMATE_MAX_JOINTS = 71
UNIMATE_FEATURE_DIM = 12
UNIMATE_WINDOW_FRAMES = 60


def build_hml_child_slot_map(parents: np.ndarray) -> dict[int, list[int]]:
    """Dynamically map each parent joint index -> list of HML child rotation slots (zero hardcoded indices!)."""
    J = len(parents)
    slot_map: dict[int, list[int]] = {j: [] for j in range(J)}
    for child in range(J):
        p = int(parents[child])
        if 0 <= p < J:
            slot_map[p].append(child)
    return slot_map


def build_unimate_hml_mask(
    condition: MotionCondition,
    *,
    max_joints: int = UNIMATE_MAX_JOINTS,
    window_frames: int = UNIMATE_WINDOW_FRAMES,
    tail_frame_policy: str = "duplicate_last",
    lock_vel_on_contiguous: bool = False,
) -> dict[str, Any]:
    """Pure-CPU HML-12 channel mask & contract auditor (runs without PyTorch/UniMate!).

    HML-12 channel layout per joint slot `s`:
      - `0:3`: RIFKE position (for root: ch 0 & 2 are constant 0, ch 1 is root height Y;
               for non-root: IGNORED by `recover_unimate_anim_from_rot`!)
      - `3:9`: 6D rotation (first 2 columns) of `parents[s]` relative to T-pose!
               Multi-child parents (e.g. Hips, Spine2, Hands) have redundant copies in ALL child slots;
               ALL child slots MUST be locked together when constraining `parents[s]`.
      - `9:12`: local velocity (`t -> t+1`). Never locked on isolated frames to guarantee zero leakage!
    """
    validate_condition(condition)
    T = condition.num_frames
    J = condition.num_joints
    root_idx = condition.skeleton.root_idx

    if J > max_joints:
        raise ValidationError(
            f"Skeleton has {J} joints, exceeding UniMate max_joints={max_joints}",
            code="UNSUPPORTED_JOINT_COUNT",
        )

    # Explicit 60 vs 61 frame handling (N poses -> N-1 features!)
    if T > window_frames + 1:
        raise ValidationError(
            f"UniMate v0.1 supports at most {window_frames} feature frames ({window_frames} or {window_frames + 1} poses); "
            f"got {T} frames. Slice to a 60-frame window or configure an explicit windowing policy.",
            code="UNSUPPORTED_WINDOW_LENGTH",
        )

    if T == window_frames + 1:
        if tail_frame_policy == "exact_61":
            n_feat_valid = window_frames
            n_input_poses = window_frames + 1
            tail_note = "61 input poses -> 60 HML feature frames; decoder outputs 60 poses (tail pose t=60 used only for t=59->60 velocity)."
        else:
            raise ValidationError(
                f"Got 61 poses with tail_frame_policy={tail_frame_policy!r}; set tail_frame_policy='exact_61' to explicitly accept 61->60 feature encoding.",
                code="AMBIGUOUS_61_FRAME_TAIL",
            )
    else:
        if tail_frame_policy not in ("duplicate_last", "exact_61"):
            raise ValidationError(f"Unknown tail_frame_policy: {tail_frame_policy!r}", code="INVALID_POLICY")
        n_feat_valid = T
        n_input_poses = T + 1
        tail_note = f"{T} input poses padded by duplicating last pose -> {T + 1} poses -> {T} HML feature frames (decoded to {T} poses)."

    slot_map = build_hml_child_slot_map(condition.skeleton.parents)
    mask = np.zeros((1, max_joints, UNIMATE_FEATURE_DIM, window_frames), dtype=bool)

    warnings: list[str] = []
    # Map rot_mask[t, parent] -> ALL HML child slots `c` of `parent` (channels 3:9)
    for t in range(n_feat_valid):
        for p in range(J):
            if condition.rot_mask[t, p]:
                children = slot_map[p]
                for c in children:
                    mask[0, c, 3:9, t] = True
        # Position channels (0:3)
        for j in range(J):
            if j == root_idx:
                if condition.root_pos_mask[t]:
                    mask[0, root_idx, 1, t] = True  # Root absolute height Y
            elif condition.pos_mask[t, j]:
                mask[0, j, 0:3, t] = True
        # Optional velocity locking ONLY when BOTH t and t+1 are observed and explicitly opted in
        if lock_vel_on_contiguous and t + 1 < n_feat_valid:
            if condition.root_pos_mask[t] and condition.root_pos_mask[t + 1]:
                mask[0, root_idx, 9:12, t] = True

    # Pad frames beyond n_feat_valid are pinned to constant padded reference
    if n_feat_valid < window_frames:
        mask[0, :J, :, n_feat_valid:window_frames] = True

    # Capability & decoupling warnings
    if condition.num_edges > 0 and bool(condition.dir_mask.any()) and not bool(condition.twist_observable.any()):
        warnings.append(
            "UniMate HML-12 has no native bone-direction channel; direction constraints are approximated by locking "
            "6D minimal-arc Swing rotations in child slots (assumes neutral axial twist)."
        )
    non_root_pos_no_rot = False
    for j in range(J):
        if j != root_idx and bool(np.any(condition.pos_mask[:n_feat_valid, j])):
            p = int(condition.skeleton.parents[j])
            if p >= 0 and not bool(np.any(condition.rot_mask[:n_feat_valid, p])):
                non_root_pos_no_rot = True
                break
    if non_root_pos_no_rot:
        warnings.append(
            "Non-root pos_mask is set without parent rot_mask: UniMate's recover_unimate_anim_from_rot ignores "
            "non-root 0:3 position channels, which causes RIC-FK decoupling."
        )
    if not lock_vel_on_contiguous:
        warnings.append(
            "Velocity channels (9:12) are kept unlocked to prevent cross-frame hidden-frame leakage."
        )

    # Multi-child slot audit summary (by joint ID)
    multi_child_slots = {
        condition.skeleton.joint_ids[p]: [condition.skeleton.joint_ids[c] for c in cs]
        for p, cs in slot_map.items()
        if len(cs) > 1
    }

    return {
        "feature_shape": [1, max_joints, UNIMATE_FEATURE_DIM, window_frames],
        "n_input_poses_requested": T,
        "n_encoded_poses": n_input_poses,
        "n_feat_valid": n_feat_valid,
        "tail_frame_policy": tail_frame_policy,
        "tail_note": tail_note,
        "hml_mask": mask,
        "locked_cell_count": int(mask[0, :J, :, :n_feat_valid].sum()),
        "total_valid_cells": int(J * UNIMATE_FEATURE_DIM * n_feat_valid),
        "locked_fraction": round(float(mask[0, :J, :, :n_feat_valid].mean()), 6),
        "rot_slot_locked_fraction": round(float(mask[0, :J, 3:9, :n_feat_valid].mean()), 6),
        "vel_channel_locked_count": int(mask[0, :J, 9:12, :n_feat_valid].sum()),
        "multi_child_parent_slots": multi_child_slots,
        "warnings": warnings,
    }


class UniMateAdapter(MotionBackend):
    """UniMate (HML-12) backend adapter with CPU dry-run auditing and GPU execution."""

    name = "unimate"

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_name=self.name,
            requires_gpu=True,
            supports_positions=False,  # Non-root 0:3 is ignored during FK decoding!
            supports_rotations=True,
            supports_directions_native=False,
            supports_root_translation=True,
            supports_text_prompt=True,
            supports_initial_pose_refinement=True,
            max_frames=UNIMATE_WINDOW_FRAMES + 1,
            fixed_window_frames=UNIMATE_WINDOW_FRAMES,
            feature_representation="HML-12 (RIFKE_pos[3] + child_slot_parent_rot6d[6] + local_vel[3])",
            notes=[
                "Parent bone rotation is stored in ALL child joint slots (3:9), including multi-child replicas.",
                "Non-root position channels (0:3) are ignored by recover_unimate_anim_from_rot (RIC-FK decoupling).",
                "Encodes N poses -> N-1 features; fixed 60-feature window.",
                "Supports ICPlan partial-noise Flow Matching refinement (default t_start=0.75) and optional R5.",
            ],
        )

    def prepare_inputs(
        self,
        condition: MotionCondition,
        initial_pose: Optional[MotionInitialPose] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        opts = dict(options or {})
        assets_root = opts.get("assets_root")
        audit = build_unimate_hml_mask(
            condition,
            tail_frame_policy=str(opts.get("tail_frame_policy", "duplicate_last")),
            lock_vel_on_contiguous=bool(opts.get("lock_vel_on_contiguous", False)),
        )
        t_start = float(opts.get("t_start", 0.75))
        steps = int(opts.get("steps", 50))
        use_text = bool(opts.get("use_text_prompt", bool(condition.action_description)))
        prompt_text = (condition.action_description or "") if use_text else ""

        warnings = list(audit["warnings"])
        if t_start > 0.0 and initial_pose is None:
            warnings.append("t_start > 0 without prebuilt initial_pose: adapter will build PCHIP initial pose before sampling.")
        if use_text and not prompt_text:
            warnings.append("use_text_prompt=True but condition.action_description is empty; using empty prompt.")

        # Check runtime asset availability (non-fatal during dry-run; clearly reported!)
        uni_repo = resolve_asset_path(opts.get("unimate_repo"), assets_root)
        ckpt_dir = resolve_asset_path(opts.get("checkpoint_dir"), assets_root)
        rig_cond = resolve_asset_path(opts.get("rig_cond_npy"), assets_root)
        missing_assets = []
        for label, p in (("unimate_repo", uni_repo), ("checkpoint_dir", ckpt_dir), ("rig_cond_npy", rig_cond)):
            if p is None or not p.exists():
                missing_assets.append(f"{label}={p}")
        if missing_assets:
            warnings.append(f"UniMate runtime assets not found for live GPU execution: {', '.join(missing_assets)}")

        return {
            "backend": self.name,
            "feature_shape": audit["feature_shape"],
            "n_input_poses_requested": audit["n_input_poses_requested"],
            "n_encoded_poses": audit["n_encoded_poses"],
            "n_feat_valid": audit["n_feat_valid"],
            "tail_frame_policy": audit["tail_frame_policy"],
            "tail_note": audit["tail_note"],
            "locked_cell_count": audit["locked_cell_count"],
            "total_valid_cells": audit["total_valid_cells"],
            "locked_fraction": audit["locked_fraction"],
            "rot_slot_locked_fraction": audit["rot_slot_locked_fraction"],
            "vel_channel_locked_count": audit["vel_channel_locked_count"],
            "multi_child_parent_slots": audit["multi_child_parent_slots"],
            "hml_mask": audit["hml_mask"],
            "t_start": t_start,
            "steps": steps,
            "cfg_scale": float(opts.get("cfg_scale", 3.0)),
            "seed": int(opts.get("seed", 42)),
            "use_text_prompt": use_text,
            "prompt_text": prompt_text,
            "apply_r5": bool(opts.get("apply_r5", False)),
            "missing_assets": missing_assets,
            "warnings": warnings,
        }

    def generate(
        self,
        condition: MotionCondition,
        initial_pose: Optional[MotionInitialPose] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> MotionResult:
        t0 = time.perf_counter()
        opts = dict(options or {})
        prep = self.prepare_inputs(condition, initial_pose=initial_pose, options=opts)
        if prep["missing_assets"]:
            raise RuntimeError(
                "UniMate backend cannot run GPU generation because required runtime assets are missing: "
                + ", ".join(prep["missing_assets"])
            )

        init = initial_pose if initial_pose is not None else build_initial_pose(condition, method="pchip")
        assets_root = Path(opts.get("assets_root") or Path.cwd()).resolve()
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory(prefix="mb_unimate_") as tmp:
            tmp_dir = Path(tmp)
            cond_dir = save_condition_bundle(condition, tmp_dir / "condition")
            init_dir = save_initial_pose_bundle(init, tmp_dir / "initial_pose")
            out_dir = tmp_dir / "result"
            cfg_file = tmp_dir / "worker_cfg.json"
            worker_cfg = {
                "seed": prep["seed"],
                "t_start": prep["t_start"],
                "steps": prep["steps"],
                "cfg_scale": prep["cfg_scale"],
                "tail_frame_policy": prep["tail_frame_policy"],
                "lock_vel_on_contiguous": bool(opts.get("lock_vel_on_contiguous", False)),
                "use_text_prompt": prep["use_text_prompt"],
                "prompt_text": prep["prompt_text"],
                "apply_r5": prep["apply_r5"],
                "unimate_repo": str(resolve_asset_path(opts["unimate_repo"], assets_root)),
                "checkpoint_dir": str(resolve_asset_path(opts["checkpoint_dir"], assets_root)),
                "rig_cond_npy": str(resolve_asset_path(opts["rig_cond_npy"], assets_root)),
                "rig_key": str(opts.get("rig_key", "XBot52")),
            }
            cfg_file.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

            env_vars: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            if opts.get("hf_home"):
                env_vars["HF_HOME"] = str(opts["hf_home"])
            proc = run_worker_module(
                "motionbridge.backends._unimate_worker",
                [
                    "--condition", str(cond_dir),
                    "--initial_pose", str(init_dir),
                    "--config", str(cfg_file),
                    "--out", str(out_dir),
                ],
                repo_root=repo_root,
                wsl_distro=opts.get("wsl_distro"),
                conda_env=opts.get("conda_env", "unimate"),
                python_executable=opts.get("python_executable"),
                env_vars=env_vars,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"UniMate worker failed (rc={proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            res = load_result_bundle(out_dir)

        res.elapsed_s = round(time.perf_counter() - t0, 4)
        res.warnings = list(dict.fromkeys(list(prep["warnings"]) + list(res.warnings)))
        validate_result(res)
        return res
