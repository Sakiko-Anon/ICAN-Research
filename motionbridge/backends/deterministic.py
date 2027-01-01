"""Deterministic CPU backend (Direct IK / SLERP / PCHIP) — zero GPU weights, zero fake feature tensors."""

from __future__ import annotations

import time
from typing import Any, Optional

from motionbridge.backends.base import BackendCapabilities, MotionBackend
from motionbridge.kinematics.fk import check_bone_lengths
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.result import MotionInitialPose, MotionResult
from motionbridge.schema.validation import validate_condition, validate_result


class DeterministicBackend(MotionBackend):
    """Pure-CPU deterministic IK / SLERP / PCHIP motion backend."""

    name = "deterministic"

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_name=self.name,
            requires_gpu=False,
            supports_positions=True,
            supports_rotations=True,
            supports_directions_native=True,
            supports_root_translation=True,
            supports_text_prompt=False,
            supports_initial_pose_refinement=False,
            max_frames=None,
            fixed_window_frames=None,
            feature_representation="kinematic_fk_only",
            notes=[
                "Directly solves direction-aligned Swing IK + SLERP/PCHIP interpolation on target SkeletonSpec.",
                "Does NOT fabricate 12D (HML-12) or 17D (KTJD-17) feature tensors.",
                "Ignores action_description text prompts (emits warning if provided).",
                "Direction-only observations leave axial twist at minimal-arc neutral.",
            ],
        )

    def prepare_inputs(
        self,
        condition: MotionCondition,
        initial_pose: Optional[MotionInitialPose] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        validate_condition(condition)
        opts = dict(options or {})
        method = str(opts.get("method", initial_pose.method if initial_pose is not None else "pchip"))
        warnings: list[str] = []
        if condition.action_description:
            warnings.append(
                "DeterministicBackend ignores action_description text prompt (pure kinematic solver)."
            )
        if condition.num_edges > 0 and bool(condition.dir_mask.any()) and not bool(condition.twist_observable.any()):
            warnings.append(
                "Direction-only constraints cannot observe axial twist; minimal-arc zero-twist Swing is used."
            )
        return {
            "backend": self.name,
            "method": method,
            "num_frames": condition.num_frames,
            "num_joints": condition.num_joints,
            "mask_summary": condition.mask_summary(),
            "warnings": warnings,
        }

    def generate(
        self,
        condition: MotionCondition,
        initial_pose: Optional[MotionInitialPose] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> MotionResult:
        t0 = time.perf_counter()
        prep = self.prepare_inputs(condition, initial_pose=initial_pose, options=options)
        opts = dict(options or {})
        method = prep["method"]

        if initial_pose is not None and initial_pose.method == method and not bool(opts.get("recompute", False)):
            init = initial_pose
        else:
            init = build_initial_pose(condition, method=method)

        elapsed = time.perf_counter() - t0
        bl_audit = check_bone_lengths(init.global_positions_fk, condition.skeleton)

        res = MotionResult(
            timestamps=init.timestamps.copy(),
            fps=init.fps,
            source_frame_ids=init.source_frame_ids.copy(),
            skeleton=condition.skeleton,
            local_rotations=init.local_rotations.copy(),
            root_positions=init.root_positions.copy(),
            global_positions_fk=init.global_positions_fk.copy(),
            global_positions_direct=None,
            backend_name=self.name,
            condition_ref=dict(init.condition_ref),
            initial_pose_ref={"method": init.method, "metadata": dict(init.metadata)},
            backend_mask_stats={
                **condition.mask_summary(),
                "observed_joint_fraction": float(init.observed_joint_mask.mean()),
                "observed_root_fraction": float(init.observed_root_mask.mean()),
            },
            action_description=condition.action_description,
            seed=None,
            backend_config={"method": method, **opts},
            elapsed_s=round(elapsed, 6),
            warnings=list(prep["warnings"]),
            limitations=[
                "Deterministic kinematic interpolation does not synthesize novel whole-body dynamics for unobserved limbs.",
                "Axial twist on direction-only limbs is undetermined and defaults to minimal-arc Swing.",
            ],
            metadata={"bone_length_audit": bl_audit},
        )
        validate_result(res)
        return res
