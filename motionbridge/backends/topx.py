"""TopX (KTJD-17) backend adapter with decoupled position/rotation masks and Llama-3 semantic verification."""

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

TOPX_FEATURE_DIM = 17
TOPX_MAX_FRAMES = 240
TOPX_SEMANTIC_DIM = 4096


def build_topx_ktjd_mask(
    condition: MotionCondition,
    *,
    max_frames: int = TOPX_MAX_FRAMES,
    lock_vel_on_contiguous: bool = False,
) -> dict[str, Any]:
    """Pure-CPU KTJD-17 channel mask & contract auditor (runs without PyTorch/TopX!).

    KTJD-17 channel layout per joint `j` (T poses -> T frames):
      - `0:3`: root-relative position (decoded to `positions_direct`; does NOT drive FK!)
      - `3:9`: world rest-delta 6D rotation (column order; drives FK!)
      - `9:12`: velocity
      - `12`: foot/joint contact
      - `13:15`: root smooth XZ (root joint only)
      - `15:17`: root heading sin/cos (root joint only)
    """
    validate_condition(condition)
    T = condition.num_frames
    J = condition.num_joints
    root_idx = condition.skeleton.root_idx

    if T > max_frames:
        raise ValidationError(
            f"TopX v0.1 supports at most {max_frames} frames (got {T}); slice sequence or provide an explicit window strategy.",
            code="UNSUPPORTED_SEQUENCE_LENGTH",
        )

    mask = np.zeros((T, J, TOPX_FEATURE_DIM), dtype=bool)
    mask[:, :, 0:3] = condition.pos_mask[:, :, None]
    mask[:, :, 3:9] = condition.rot_mask[:, :, None]
    mask[:, root_idx, 13:15] = condition.root_pos_mask[:, None]
    mask[:, root_idx, 15:17] = condition.root_rot_mask[:, None]

    if lock_vel_on_contiguous and T >= 2:
        obs_both_j = condition.pos_mask & condition.rot_mask
        both = obs_both_j[:-1] & obs_both_j[1:]
        mask[:-1, :, 9:13] |= both[:, :, None]
        last_ok = obs_both_j[-2] & obs_both_j[-1]
        mask[-1, last_ok, 9:13] = True

    warnings: list[str] = []
    if condition.num_edges > 0 and bool(condition.dir_mask.any()) and not bool(condition.twist_observable.any()):
        warnings.append(
            "TopX KTJD-17 has no pure bone-direction channel; locking 3:9 6D rotations from minimal-arc Swing "
            "assumes neutral axial twist (not an exact direction-only constraint)."
        )
    pos_without_rot = condition.pos_mask & (~condition.rot_mask)
    pos_without_rot[:, root_idx] = False
    if bool(np.any(pos_without_rot)):
        warnings.append(
            "Non-root pos_mask is enabled on joints without rot_mask: TopX decodes FK solely from 3:9 rotations, "
            "so direct position channels (0:3) can hit constraints while FK decouples."
        )

    return {
        "feature_shape": [T, J, TOPX_FEATURE_DIM],
        "ktjd_mask": mask,
        "locked_cell_count": int(mask.sum()),
        "total_cells": int(mask.size),
        "locked_fraction": round(float(mask.mean()), 6),
        "pos_channel_locked_fraction": round(float(mask[:, :, 0:3].mean()), 6),
        "rot_channel_locked_fraction": round(float(mask[:, :, 3:9].mean()), 6),
        "vel_channel_locked_count": int(mask[:, :, 9:13].sum()),
        "root_xz_locked_fraction": round(float(mask[:, root_idx, 13:15].mean()), 6),
        "root_heading_locked_fraction": round(float(mask[:, root_idx, 15:17].mean()), 6),
        "warnings": warnings,
    }


class TopXAdapter(MotionBackend):
    """TopX (KTJD-17) backend adapter with CPU dry-run auditing and GPU execution."""

    name = "topx"

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_name=self.name,
            requires_gpu=True,
            supports_positions=True,  # Direct position channels 0:3 (decoupled from FK unless 3:9 locked!)
            supports_rotations=True,
            supports_directions_native=False,
            supports_root_translation=True,
            supports_text_prompt=True,
            supports_initial_pose_refinement=True,
            max_frames=TOPX_MAX_FRAMES,
            fixed_window_frames=None,
            feature_representation="KTJD-17 (pos[3] + world_rest_delta_rot6d[6] + vel[3] + contact[1] + root_xz[2] + heading[2])",
            notes=[
                "Encodes T poses -> T frames (up to 240 frames for topx.pt).",
                "Supports independent position (0:3), rotation (3:9), root XZ (13:15), and heading (15:17) masks.",
                "FK output is driven by 3:9 rotations + root; non-root 0:3 positions are decoded separately as global_positions_direct.",
                "Requires official Llama-3 LLM2Vec semantic embeddings (joint_sem [J, 4096] and text_emb [4096]); never substitute Mistral.",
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
        audit = build_topx_ktjd_mask(
            condition,
            lock_vel_on_contiguous=bool(opts.get("lock_vel_on_contiguous", False)),
        )

        steps = int(opts.get("steps", 50))
        t_start_req = float(opts.get("t_start", 0.75))
        i_start = max(0, min(steps - 1, int(round(t_start_req * steps))))
        t_start_actual = float(i_start / steps)

        use_text = bool(opts.get("use_text_prompt", bool(condition.action_description)))
        warnings = list(audit["warnings"])

        # Semantic cache & runtime asset audit
        topx_repo = resolve_asset_path(opts.get("topx_repo"), assets_root)
        ckpt_path = resolve_asset_path(opts.get("checkpoint_path"), assets_root)
        rig_cache = resolve_asset_path(opts.get("rig_cache_npz"), assets_root)
        joint_sem_path = resolve_asset_path(opts.get("joint_sem_npy"), assets_root)
        text_emb_path = resolve_asset_path(opts.get("text_emb_npy"), assets_root) if use_text else None
        zero_text_path = resolve_asset_path(opts.get("zero_text_emb_npy"), assets_root)

        missing_assets: list[str] = []
        for label, p in (("topx_repo", topx_repo), ("checkpoint_path", ckpt_path), ("rig_cache_npz", rig_cache)):
            if p is None or not p.exists():
                missing_assets.append(f"{label}={p}")

        semantic_status: dict[str, Any] = {
            "joint_sem_path": str(joint_sem_path) if joint_sem_path else None,
            "text_emb_path": str(text_emb_path) if text_emb_path else None,
            "zero_text_emb_path": str(zero_text_path) if zero_text_path else None,
            "use_text_prompt": use_text,
            "action_description": condition.action_description,
            "encoder_contract": "LLM2Vec-Meta-Llama-3-8B-Instruct (official 4096-D space; do NOT substitute Mistral-7B)",
        }

        if joint_sem_path is None or not joint_sem_path.is_file():
            missing_assets.append(f"joint_sem_npy={joint_sem_path}")
            semantic_status["joint_sem_status"] = "MISSING"
            semantic_status["preparation_hint"] = (
                f"Generate [J={condition.num_joints}, 4096] joint_sem.npy for skeleton '{condition.skeleton.skeleton_id}' "
                "using LLM2Vec-Meta-Llama-3-8B-Instruct (see experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_llm2vec.py)."
            )
            warnings.append(semantic_status["preparation_hint"])
        else:
            jsem_arr = np.load(joint_sem_path, allow_pickle=False)
            if jsem_arr.shape != (condition.num_joints, TOPX_SEMANTIC_DIM):
                raise ValidationError(
                    f"joint_sem shape {jsem_arr.shape} != ({condition.num_joints}, {TOPX_SEMANTIC_DIM}) "
                    f"for skeleton '{condition.skeleton.skeleton_id}'. Regenerate joint_sem with LLM2Vec-Llama-3-8B.",
                    code="JOINT_SEM_SHAPE_MISMATCH",
                )
            semantic_status["joint_sem_status"] = "OK"
            semantic_status["joint_sem_shape"] = list(jsem_arr.shape)

        if use_text:
            if text_emb_path is None or not text_emb_path.is_file():
                if "automatic" in condition.mapping_ref:
                    missing_assets.append(f"text_emb_npy={text_emb_path}")
                warnings.append(
                    f"use_text_prompt=True but text_emb_npy not found ({text_emb_path}); will fall back to zero_text_emb if available."
                )
                semantic_status["text_emb_status"] = "FALLBACK_ZERO"
            else:
                temb = np.load(text_emb_path, allow_pickle=False)
                if temb.shape != (TOPX_SEMANTIC_DIM,):
                    raise ValidationError(
                        f"text_emb shape {temb.shape} != ({TOPX_SEMANTIC_DIM},)",
                        code="TEXT_EMB_SHAPE_MISMATCH",
                    )
                semantic_status["text_emb_status"] = "OK"
        else:
            semantic_status["text_emb_status"] = "ZERO_DISABLED"

        if missing_assets:
            warnings.append(f"TopX runtime assets missing for live GPU execution: {', '.join(missing_assets)}")

        return {
            "backend": self.name,
            "feature_shape": audit["feature_shape"],
            "ktjd_mask": audit["ktjd_mask"],
            "locked_cell_count": audit["locked_cell_count"],
            "total_cells": audit["total_cells"],
            "locked_fraction": audit["locked_fraction"],
            "pos_channel_locked_fraction": audit["pos_channel_locked_fraction"],
            "rot_channel_locked_fraction": audit["rot_channel_locked_fraction"],
            "vel_channel_locked_count": audit["vel_channel_locked_count"],
            "root_xz_locked_fraction": audit["root_xz_locked_fraction"],
            "root_heading_locked_fraction": audit["root_heading_locked_fraction"],
            "t_start_requested": t_start_req,
            "i_start": i_start,
            "t_start_actual": t_start_actual,
            "steps": steps,
            "cfg_text": float(opts.get("cfg_text", 2.0)),
            "seed": int(opts.get("seed", 42)),
            "apply_r5": bool(opts.get("apply_r5", False)),
            "semantic_audit": semantic_status,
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
                "TopX backend cannot run GPU generation because required runtime assets are missing: "
                + ", ".join(prep["missing_assets"])
            )

        init = initial_pose if initial_pose is not None else build_initial_pose(condition, method="pchip")
        assets_root = Path(opts.get("assets_root") or Path.cwd()).resolve()
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory(prefix="mb_topx_") as tmp:
            tmp_dir = Path(tmp)
            cond_dir = save_condition_bundle(condition, tmp_dir / "condition")
            init_dir = save_initial_pose_bundle(init, tmp_dir / "initial_pose")
            out_dir = tmp_dir / "result"
            cfg_file = tmp_dir / "worker_cfg.json"
            worker_cfg = {
                "seed": prep["seed"],
                "t_start": prep["t_start_requested"],
                "steps": prep["steps"],
                "cfg_text": prep["cfg_text"],
                "lock_vel_on_contiguous": bool(opts.get("lock_vel_on_contiguous", False)),
                "use_text_prompt": bool(prep["semantic_audit"]["use_text_prompt"]),
                "apply_r5": prep["apply_r5"],
                "topx_repo": str(resolve_asset_path(opts["topx_repo"], assets_root)),
                "checkpoint_path": str(resolve_asset_path(opts["checkpoint_path"], assets_root)),
                "rig_cache_npz": str(resolve_asset_path(opts["rig_cache_npz"], assets_root)),
                "joint_sem_npy": str(resolve_asset_path(opts["joint_sem_npy"], assets_root)),
                "text_emb_npy": str(resolve_asset_path(opts.get("text_emb_npy"), assets_root))
                if opts.get("text_emb_npy")
                else "",
                "zero_text_emb_npy": str(resolve_asset_path(opts.get("zero_text_emb_npy"), assets_root))
                if opts.get("zero_text_emb_npy")
                else "",
            }
            cfg_file.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

            proc = run_worker_module(
                "motionbridge.backends._topx_worker",
                [
                    "--condition", str(cond_dir),
                    "--initial_pose", str(init_dir),
                    "--config", str(cfg_file),
                    "--out", str(out_dir),
                ],
                repo_root=repo_root,
                wsl_distro=opts.get("wsl_distro"),
                conda_env=opts.get("conda_env", "topx"),
                python_executable=opts.get("python_executable"),
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"TopX worker failed (rc={proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            res = load_result_bundle(out_dir)

        res.elapsed_s = round(time.perf_counter() - t0, 4)
        res.warnings = list(dict.fromkeys(list(prep["warnings"]) + list(res.warnings)))
        validate_result(res)
        return res
