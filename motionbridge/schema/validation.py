"""Strict structural, geometric, and provenance validators for all MotionBridge contracts."""

from __future__ import annotations

import numpy as np

from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.mapping import MappingSpec
from motionbridge.schema.observation import ConfidenceKind, MotionObservation, Provenance
from motionbridge.schema.result import MotionInitialPose, MotionResult
from motionbridge.schema.rig import ProxySpec, SkeletonSpec


class ValidationError(ValueError):
    """Structured validation error carrying an explicit machine-readable code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.detail = message


def _check_finite(arr: np.ndarray, name: str, mask: np.ndarray | None = None) -> None:
    if mask is None:
        if not np.all(np.isfinite(arr)):
            raise ValidationError(f"Array '{name}' contains NaN or Inf values", code="NON_FINITE_ARRAY")
    else:
        if np.any(mask) and not np.all(np.isfinite(arr[mask])):
            raise ValidationError(
                f"Array '{name}' contains NaN or Inf values at valid/masked entries",
                code="NON_FINITE_MASKED_ENTRY",
            )


def _check_unit_quats(arr: np.ndarray, name: str, mask: np.ndarray | None = None, tol: float = 1e-3) -> None:
    norms = np.linalg.norm(arr, axis=-1)
    if mask is not None:
        if not np.any(mask):
            return
        norms = norms[mask]
    max_err = float(np.max(np.abs(norms - 1.0))) if norms.size else 0.0
    if max_err > tol:
        raise ValidationError(
            f"Quaternion array '{name}' is not unit length (max |norm-1|={max_err:.3e})",
            code="NON_UNIT_QUATERNION",
        )


def _check_strict_timestamps(ts: np.ndarray, name: str = "timestamps") -> None:
    if ts.ndim != 1 or len(ts) == 0:
        raise ValidationError(f"'{name}' must be a non-empty 1D array, got {ts.shape}", code="BAD_TIMESTAMPS")
    _check_finite(ts, name)
    if len(ts) >= 2 and not np.all(np.diff(ts) > 0.0):
        raise ValidationError(f"'{name}' must be strictly increasing", code="NON_MONOTONIC_TIMESTAMPS")


def validate_skeleton(skel: SkeletonSpec) -> None:
    if not skel.skeleton_id:
        raise ValidationError("skeleton_id must be non-empty", code="EMPTY_SKELETON_ID")
    J = skel.num_joints
    if J < 1:
        raise ValidationError("Skeleton must have at least 1 joint", code="EMPTY_SKELETON")
    if len(set(skel.joint_ids)) != J:
        raise ValidationError("Duplicate joint_ids in SkeletonSpec", code="DUPLICATE_JOINT_ID")
    if len(skel.joint_names) != J:
        raise ValidationError("joint_names length mismatch", code="SHAPE_MISMATCH")
    if skel.parents.shape != (J,):
        raise ValidationError(f"parents shape {skel.parents.shape} != ({J},)", code="SHAPE_MISMATCH")
    if skel.rest_offsets.shape != (J, 3):
        raise ValidationError(f"rest_offsets shape {skel.rest_offsets.shape} != ({J}, 3)", code="SHAPE_MISMATCH")
    if skel.rest_local_rotations.shape != (J, 4):
        raise ValidationError(
            f"rest_local_rotations shape {skel.rest_local_rotations.shape} != ({J}, 4)",
            code="SHAPE_MISMATCH",
        )
    if skel.rest_global_positions.shape != (J, 3):
        raise ValidationError(
            f"rest_global_positions shape {skel.rest_global_positions.shape} != ({J}, 3)",
            code="SHAPE_MISMATCH",
        )
    _check_finite(skel.rest_offsets, "rest_offsets")
    _check_finite(skel.rest_local_rotations, "rest_local_rotations")
    _check_finite(skel.rest_global_positions, "rest_global_positions")
    _check_unit_quats(skel.rest_local_rotations, "rest_local_rotations")
    if skel.frame_spec.quat_order != "wxyz":
        raise ValidationError(
            f"Only quat_order='wxyz' is supported in v0.1, got {skel.frame_spec.quat_order!r}",
            code="UNSUPPORTED_QUAT_ORDER",
        )
    try:
        order = skel.topological_order()
    except ValueError as exc:
        raise ValidationError(str(exc), code="INVALID_TREE") from exc
    if order[0] != skel.root_idx:
        raise ValidationError(
            f"root_idx={skel.root_idx} does not match tree root {order[0]}",
            code="ROOT_IDX_MISMATCH",
        )


def validate_proxy(proxy: ProxySpec) -> None:
    if not proxy.proxy_id:
        raise ValidationError("proxy_id must be non-empty", code="EMPTY_PROXY_ID")
    if len(proxy.part_ids) == 0:
        raise ValidationError("ProxySpec must declare at least 1 part_id", code="EMPTY_PROXY")
    if len(set(proxy.part_ids)) != len(proxy.part_ids):
        raise ValidationError("Duplicate part_ids in ProxySpec", code="DUPLICATE_PART_ID")
    if len(proxy.part_names) != len(proxy.part_ids):
        raise ValidationError("part_names length mismatch", code="SHAPE_MISMATCH")
    part_set = set(proxy.part_ids)
    for a, b in proxy.connections:
        if a not in part_set or b not in part_set:
            raise ValidationError(
                f"Connection ({a!r}, {b!r}) references unknown part_id",
                code="UNKNOWN_PROXY_PART",
            )


def validate_observation(obs: MotionObservation) -> None:
    _check_strict_timestamps(obs.timestamps, "observation.timestamps")
    T = obs.num_frames
    if obs.source_frame_ids.shape != (T,):
        raise ValidationError("source_frame_ids shape mismatch", code="SHAPE_MISMATCH")
    if obs.confidence_kind not in ConfidenceKind.ALL:
        raise ValidationError(f"Invalid confidence_kind: {obs.confidence_kind!r}", code="INVALID_CONFIDENCE_KIND")
    K = obs.num_parts
    N = obs.num_joints
    if len(set(obs.part_ids)) != K:
        raise ValidationError("Duplicate part_ids in MotionObservation", code="DUPLICATE_PART_ID")
    if len(set(obs.joint_ids)) != N:
        raise ValidationError("Duplicate joint_ids in MotionObservation", code="DUPLICATE_JOINT_ID")

    if K > 0:
        if obs.bbox_corners is not None and obs.bbox_corners.shape != (T, K, 8, 3):
            raise ValidationError("bbox_corners shape mismatch", code="SHAPE_MISMATCH")
        if obs.part_centers is not None:
            if obs.part_centers.shape != (T, K, 3):
                raise ValidationError("part_centers shape mismatch", code="SHAPE_MISMATCH")
            if obs.center_valid is None or obs.center_valid.shape != (T, K):
                raise ValidationError("center_valid must match (T, K)", code="SHAPE_MISMATCH")
            _check_finite(obs.part_centers, "part_centers", obs.center_valid)
        if obs.part_directions is not None:
            if obs.part_directions.shape != (T, K, 3):
                raise ValidationError("part_directions shape mismatch", code="SHAPE_MISMATCH")
            if obs.direction_valid is None or obs.direction_valid.shape != (T, K):
                raise ValidationError("direction_valid must match (T, K)", code="SHAPE_MISMATCH")
            _check_finite(obs.part_directions, "part_directions", obs.direction_valid)
            if np.any(obs.direction_valid):
                norms = np.linalg.norm(obs.part_directions[obs.direction_valid], axis=-1)
                if float(np.max(np.abs(norms - 1.0))) > 1e-3:
                    raise ValidationError("Valid part_directions must be unit vectors", code="NON_UNIT_DIRECTION")
        if obs.part_rotations is not None:
            if obs.part_rotations.shape != (T, K, 4):
                raise ValidationError("part_rotations shape mismatch", code="SHAPE_MISMATCH")
            if obs.rotation_valid is None or obs.rotation_valid.shape != (T, K):
                raise ValidationError("rotation_valid must match (T, K)", code="SHAPE_MISMATCH")
            _check_finite(obs.part_rotations, "part_rotations", obs.rotation_valid)
            _check_unit_quats(obs.part_rotations, "part_rotations", obs.rotation_valid)
        if obs.provenance_part is not None:
            if obs.provenance_part.shape != (T, K):
                raise ValidationError("provenance_part shape mismatch", code="SHAPE_MISMATCH")
            bad = set(np.unique(obs.provenance_part).tolist()) - Provenance.ALL
            if bad:
                raise ValidationError(f"Unknown provenance values in provenance_part: {bad}", code="INVALID_PROVENANCE")

    if N > 0:
        if obs.joint_positions is not None:
            if obs.joint_positions.shape != (T, N, 3):
                raise ValidationError("joint_positions shape mismatch", code="SHAPE_MISMATCH")
            if obs.joint_pos_valid is None or obs.joint_pos_valid.shape != (T, N):
                raise ValidationError("joint_pos_valid must match (T, N)", code="SHAPE_MISMATCH")
            _check_finite(obs.joint_positions, "joint_positions", obs.joint_pos_valid)
        if obs.joint_rotations is not None:
            if obs.joint_rotations.shape != (T, N, 4):
                raise ValidationError("joint_rotations shape mismatch", code="SHAPE_MISMATCH")
            if obs.joint_rot_valid is None or obs.joint_rot_valid.shape != (T, N):
                raise ValidationError("joint_rot_valid must match (T, N)", code="SHAPE_MISMATCH")
            _check_finite(obs.joint_rotations, "joint_rotations", obs.joint_rot_valid)
            _check_unit_quats(obs.joint_rotations, "joint_rotations", obs.joint_rot_valid)


def validate_mapping(mapping: MappingSpec, proxy: ProxySpec, target: SkeletonSpec) -> None:
    """Validate explicit mapping against proxy and target skeleton without any hardcoded indices."""
    validate_proxy(proxy)
    validate_skeleton(target)
    if mapping.source_proxy != proxy.proxy_id:
        raise ValidationError(
            f"Mapping source_proxy '{mapping.source_proxy}' != proxy '{proxy.proxy_id}'",
            code="PROXY_ID_MISMATCH",
        )
    if mapping.target_skeleton != target.skeleton_id:
        raise ValidationError(
            f"Mapping target_skeleton '{mapping.target_skeleton}' != target '{target.skeleton_id}'",
            code="SKELETON_ID_MISMATCH",
        )

    seen_edges: dict[tuple[str, str], str] = {}
    seen_parts: set[str] = set()
    for ch in mapping.chains:
        if ch.anchor_joint is not None and not target.has_joint(ch.anchor_joint):
            raise ValidationError(
                f"Chain '{ch.role}' anchor_joint '{ch.anchor_joint}' not in target skeleton '{target.skeleton_id}'",
                code="MISSING_JOINT",
            )
        if not ch.parts:
            raise ValidationError(f"Chain '{ch.role}' has no parts", code="EMPTY_CHAIN")
        for pm in ch.parts:
            if not proxy.has_part(pm.source_part):
                raise ValidationError(
                    f"Source part '{pm.source_part}' not found in proxy '{proxy.proxy_id}'",
                    code="MISSING_PROXY_PART",
                )
            if pm.source_part in seen_parts:
                raise ValidationError(
                    f"Source part '{pm.source_part}' mapped multiple times (ambiguous conflict)",
                    code="CONFLICTING_SOURCE_PART",
                )
            seen_parts.add(pm.source_part)

            if not target.has_joint(pm.target_parent):
                raise ValidationError(
                    f"Target parent joint '{pm.target_parent}' not found in skeleton '{target.skeleton_id}'",
                    code="MISSING_JOINT",
                )
            if not target.has_joint(pm.target_child):
                raise ValidationError(
                    f"Target child joint '{pm.target_child}' not found in skeleton '{target.skeleton_id}'",
                    code="MISSING_JOINT",
                )
            if pm.target_parent == pm.target_child:
                raise ValidationError(
                    f"Self-loop edge ({pm.target_parent} -> {pm.target_child}) is invalid",
                    code="INVALID_EDGE",
                )
            if target.has_edge(pm.target_child, pm.target_parent):
                raise ValidationError(
                    f"Reversed edge [{pm.target_parent}, {pm.target_child}]: "
                    f"'{pm.target_child}' is actually the parent of '{pm.target_parent}'",
                    code="REVERSED_EDGE",
                )
            if not target.has_edge(pm.target_parent, pm.target_child):
                # Check if multi-hop ancestor-descendant -> explicitly unsupported in v0.1
                p_idx = target.joint_index(pm.target_parent)
                c_idx = target.joint_index(pm.target_child)
                cur = int(target.parents[c_idx])
                hops = 1
                is_ancestor = False
                while cur >= 0:
                    if cur == p_idx:
                        is_ancestor = True
                        break
                    cur = int(target.parents[cur])
                    hops += 1
                if is_ancestor:
                    raise ValidationError(
                        f"Multi-hop edge [{pm.target_parent} -> {pm.target_child}] ({hops} hops) "
                        "is unsupported in MotionBridge v0.1; provide single-segment mappings.",
                        code="UNSUPPORTED_MULTI_HOP_CHAIN",
                    )
                raise ValidationError(
                    f"Target edge [{pm.target_parent}, {pm.target_child}] does not exist in skeleton '{target.skeleton_id}'",
                    code="NON_EXISTENT_EDGE",
                )
            edge_key = (pm.target_parent, pm.target_child)
            if edge_key in seen_edges:
                raise ValidationError(
                    f"Target edge {edge_key} mapped twice (by '{seen_edges[edge_key]}' and '{pm.source_part}')",
                    code="CONFLICTING_EDGE",
                )
            seen_edges[edge_key] = pm.source_part
            if abs(pm.direction_sign) not in (1.0,):
                raise ValidationError(
                    f"direction_sign must be +1 or -1, got {pm.direction_sign}",
                    code="INVALID_DIRECTION_SIGN",
                )

    seen_target_joints: set[str] = set()
    for jm in mapping.joint_mappings:
        if not target.has_joint(jm.target_joint):
            raise ValidationError(
                f"JointDirectMapping target_joint '{jm.target_joint}' not in skeleton '{target.skeleton_id}'",
                code="MISSING_JOINT",
            )
        if jm.target_joint in seen_target_joints:
            raise ValidationError(
                f"Duplicate JointDirectMapping for target_joint '{jm.target_joint}'",
                code="CONFLICTING_JOINT_MAPPING",
            )
        seen_target_joints.add(jm.target_joint)


def validate_condition(cond: MotionCondition) -> None:
    validate_skeleton(cond.skeleton)
    _check_strict_timestamps(cond.timestamps, "condition.timestamps")
    if cond.fps <= 0:
        raise ValidationError(f"fps must be positive, got {cond.fps}", code="INVALID_FPS")
    T = cond.num_frames
    J = cond.num_joints
    E = cond.num_edges

    expected_shapes = [
        ("source_frame_ids", cond.source_frame_ids, (T,)),
        ("positions", cond.positions, (T, J, 3)),
        ("local_rotations", cond.local_rotations, (T, J, 4)),
        ("edge_parents", cond.edge_parents, (E,)),
        ("edge_children", cond.edge_children, (E,)),
        ("bone_directions", cond.bone_directions, (T, E, 3)),
        ("root_positions", cond.root_positions, (T, 3)),
        ("root_rotations", cond.root_rotations, (T, 4)),
        ("pos_mask", cond.pos_mask, (T, J)),
        ("rot_mask", cond.rot_mask, (T, J)),
        ("dir_mask", cond.dir_mask, (T, E)),
        ("root_pos_mask", cond.root_pos_mask, (T,)),
        ("root_rot_mask", cond.root_rot_mask, (T,)),
        ("pos_provenance", cond.pos_provenance, (T, J)),
        ("rot_provenance", cond.rot_provenance, (T, J)),
        ("dir_provenance", cond.dir_provenance, (T, E)),
        ("root_pos_provenance", cond.root_pos_provenance, (T,)),
        ("root_rot_provenance", cond.root_rot_provenance, (T,)),
        ("twist_observable", cond.twist_observable, (T, J)),
    ]
    for name, arr, exp in expected_shapes:
        if arr.shape != exp:
            raise ValidationError(f"condition.{name} shape {arr.shape} != {exp}", code="SHAPE_MISMATCH")

    # Validate edge topology matches skeleton
    for e in range(E):
        p, c = int(cond.edge_parents[e]), int(cond.edge_children[e])
        if not (0 <= p < J and 0 <= c < J) or int(cond.skeleton.parents[c]) != p:
            raise ValidationError(
                f"Condition edge {e} ({p}->{c}) is not a valid parent->child edge in skeleton",
                code="INVALID_EDGE",
            )

    _check_finite(cond.positions, "condition.positions", cond.pos_mask)
    _check_finite(cond.local_rotations, "condition.local_rotations", cond.rot_mask)
    _check_unit_quats(cond.local_rotations, "condition.local_rotations", cond.rot_mask)
    _check_finite(cond.root_positions, "condition.root_positions", cond.root_pos_mask)
    _check_finite(cond.root_rotations, "condition.root_rotations", cond.root_rot_mask)
    _check_unit_quats(cond.root_rotations, "condition.root_rotations", cond.root_rot_mask)
    if E > 0 and np.any(cond.dir_mask):
        _check_finite(cond.bone_directions, "condition.bone_directions", cond.dir_mask)
        dnorms = np.linalg.norm(cond.bone_directions[cond.dir_mask], axis=-1)
        if float(np.max(np.abs(dnorms - 1.0))) > 1e-3:
            raise ValidationError("Masked bone_directions must be unit vectors", code="NON_UNIT_DIRECTION")

    # Provenance consistency checks
    for pname, parr in (
        ("pos_provenance", cond.pos_provenance),
        ("rot_provenance", cond.rot_provenance),
        ("dir_provenance", cond.dir_provenance),
        ("root_pos_provenance", cond.root_pos_provenance),
        ("root_rot_provenance", cond.root_rot_provenance),
    ):
        if parr.size:
            bad = set(np.unique(parr).tolist()) - Provenance.ALL
            if bad:
                raise ValidationError(f"Invalid provenance in {pname}: {bad}", code="INVALID_PROVENANCE")

    # Never claim twist is observable on entries solely derived from direction-only geometry
    if np.any(cond.twist_observable & (cond.rot_provenance == Provenance.GEOMETRIC_DERIVED)):
        raise ValidationError(
            "twist_observable cannot be True when rot_provenance is GEOMETRIC_DERIVED",
            code="INVALID_TWIST_CLAIM",
        )


def validate_initial_pose(init: MotionInitialPose) -> None:
    validate_skeleton(init.skeleton)
    _check_strict_timestamps(init.timestamps, "initial_pose.timestamps")
    T, J = init.num_frames, init.skeleton.num_joints
    if init.local_rotations.shape != (T, J, 4):
        raise ValidationError("initial_pose.local_rotations shape mismatch", code="SHAPE_MISMATCH")
    if init.root_positions.shape != (T, 3):
        raise ValidationError("initial_pose.root_positions shape mismatch", code="SHAPE_MISMATCH")
    if init.global_positions_fk.shape != (T, J, 3):
        raise ValidationError("initial_pose.global_positions_fk shape mismatch", code="SHAPE_MISMATCH")
    _check_finite(init.local_rotations, "initial_pose.local_rotations")
    _check_finite(init.root_positions, "initial_pose.root_positions")
    _check_finite(init.global_positions_fk, "initial_pose.global_positions_fk")
    _check_unit_quats(init.local_rotations, "initial_pose.local_rotations")


def validate_result(res: MotionResult) -> None:
    validate_skeleton(res.skeleton)
    _check_strict_timestamps(res.timestamps, "result.timestamps")
    T, J = res.num_frames, res.num_joints
    if res.local_rotations.shape != (T, J, 4):
        raise ValidationError("result.local_rotations shape mismatch", code="SHAPE_MISMATCH")
    if res.root_positions.shape != (T, 3):
        raise ValidationError("result.root_positions shape mismatch", code="SHAPE_MISMATCH")
    if res.global_positions_fk.shape != (T, J, 3):
        raise ValidationError("result.global_positions_fk shape mismatch", code="SHAPE_MISMATCH")
    _check_finite(res.local_rotations, "result.local_rotations")
    _check_finite(res.root_positions, "result.root_positions")
    _check_finite(res.global_positions_fk, "result.global_positions_fk")
    _check_unit_quats(res.local_rotations, "result.local_rotations")
    if res.global_positions_direct is not None:
        if res.global_positions_direct.shape != (T, J, 3):
            raise ValidationError("result.global_positions_direct shape mismatch", code="SHAPE_MISMATCH")
        _check_finite(res.global_positions_direct, "result.global_positions_direct")
