"""Build model-agnostic MotionCondition from MotionObservation + ProxySpec + SkeletonSpec + MappingSpec."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from motionbridge.geometry.coordinates import transform_rotations, transform_vectors
from motionbridge.geometry.rotations import (
    make_quat_hemisphere_continuous,
    mat_to_quat,
    quat_to_mat,
    unit,
)
from motionbridge.geometry.timebase import (
    build_target_timeline,
    resample_directions,
    resample_positions,
    resample_quaternions,
)
from motionbridge.kinematics.directions import solve_direction_swing_rotations
from motionbridge.kinematics.fk import forward_kinematics
from motionbridge.kinematics.ik import build_reference_pose
from motionbridge.kinematics.interpolation import select_sparse_keyframes
from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.mapping import MappingSpec
from motionbridge.schema.observation import ConfidenceKind, MotionObservation, Provenance
from motionbridge.schema.rig import ProxySpec, SkeletonSpec
from motionbridge.schema.validation import (
    validate_condition,
    validate_mapping,
    validate_observation,
)


def _apply_part_direction_calibration(
    dirs: np.ndarray,
    direction_sign: float,
    calibration_rotation_wxyz: Optional[list[float]],
) -> np.ndarray:
    out = np.asarray(dirs, dtype=np.float64) * float(direction_sign)
    if calibration_rotation_wxyz is not None:
        R_cal = quat_to_mat(np.asarray(calibration_rotation_wxyz, dtype=np.float64))
        out = np.einsum("ij,...j->...i", R_cal, out)
    finite = np.all(np.isfinite(out), axis=-1) & (np.linalg.norm(out, axis=-1) > 1e-8)
    out_norm = out.copy()
    out_norm[finite] = unit(out[finite])
    return out_norm


def _resolve_reference_pose_cfg(mapping: MappingSpec, policy: dict[str, Any]) -> dict[str, Any]:
    ref_name = str(policy.get("reference_pose", mapping.reference_pose_config.get("default", "rest")))
    presets = mapping.reference_pose_config.get("presets") or {}
    if ref_name in presets:
        return dict(presets[ref_name])
    if "edge_directions" in mapping.reference_pose_config:
        return dict(mapping.reference_pose_config)
    return {}


def build_motion_condition(
    obs: MotionObservation,
    proxy: ProxySpec,
    target: SkeletonSpec,
    mapping: MappingSpec,
    policy: Optional[dict[str, Any]] = None,
) -> MotionCondition:
    """Construct a validated, model-agnostic MotionCondition on `target`.

    Strictly preserves separation of:
      - Real observations (`OBSERVED` / `RESAMPLED`)
      - Geometric derivations (`GEOMETRIC_DERIVED`, with `twist_observable=False`)
      - Explicit reference poses (`ASSUMED`)
      - Hard constraint masks (`pos_mask`, `rot_mask`, `dir_mask`, `root_pos_mask`, `root_rot_mask`)
      - Unmasked / hidden frames (sanitized to NaN on free DOFs to prevent downstream leakage)
    """
    validate_observation(obs)
    validate_mapping(mapping, proxy, target)
    pol = dict(policy or {})
    automatic = "cache_key" in mapping.metadata
    if automatic:
        from motionbridge.mapping.assignment import check_chains
        from motionbridge.mapping.registration import require
        check_chains(mapping)
        fixed = mapping.metadata["fixed_body"]
        require(len(set(obs.part_ids)) == len(obs.part_ids) and set(obs.part_ids) <= set(proxy.part_ids) and obs.part_directions is not None
                and any(pm.source_part in obs.part_ids for _, pm in mapping.all_part_mappings()),
                "NO_REGISTERED_INPUT", "No corresponding registered segment observations")
        for field in ("up", "forward", "handedness", "length_unit", "scale"):
            require(getattr(obs.frame_spec, field) == getattr(proxy.frame_spec, field),
                    "FRAME_MISMATCH", field)
        require(pol.get("root_policy", mapping.root_policy) in
                (("reference_pose", "unconstrained") if fixed else ("unconstrained",)),
                "UNOBSERVED_ROOT", "Register fixed_body before requesting a fixed reference root")
        pol.setdefault("assume_neutral_twist_for_lock", False)
        pol.setdefault("lock_derived_positions", False)
        if mapping.metadata["status"] == "PARTIAL":
            pol["unobserved_limb_policy"] = "unconstrained"
        if not fixed or pol.get("root_policy", mapping.root_policy) != "reference_pose":
            pol["lock_derived_positions"] = False

    target_fps = float(pol.get("target_fps", obs.source_ref.get("source_fps", 30.0)))
    num_frames_opt = pol.get("num_frames")
    if num_frames_opt is None and "total_source_frames" in obs.source_ref:
        # Preserve exact original video frame count when resampling DancingBox at original FPS
        src_fps = float(obs.source_ref.get("source_fps", target_fps))
        if abs(target_fps - src_fps) < 1e-6:
            num_frames_opt = int(obs.source_ref["total_source_frames"])

    dst_t, dst_src_ids = build_target_timeline(
        obs.timestamps,
        obs.source_frame_ids,
        target_fps=target_fps,
        num_frames=num_frames_opt,
    )
    T = len(dst_t)
    J = target.num_joints

    # Explicit reference pose (NEVER treats frame 0 as rest pose!)
    ref_cfg = _resolve_reference_pose_cfg(mapping, pol)
    ref_root, ref_local_q = build_reference_pose(target, ref_cfg)
    ref_gpos_1, _ = forward_kinematics(ref_local_q[None], ref_root[None], target)
    ref_gpos = ref_gpos_1[0]  # [J, 3]

    # Pre-allocate arrays
    positions = np.full((T, J, 3), np.nan, dtype=np.float64)
    local_rotations = np.full((T, J, 4), np.nan, dtype=np.float64)
    root_positions = np.full((T, 3), np.nan, dtype=np.float64)
    root_rotations = np.full((T, 4), np.nan, dtype=np.float64)

    pos_mask = np.zeros((T, J), dtype=bool)
    rot_mask = np.zeros((T, J), dtype=bool)
    root_pos_mask = np.zeros((T,), dtype=bool)
    root_rot_mask = np.zeros((T,), dtype=bool)

    pos_prov = np.full((T, J), Provenance.UNKNOWN, dtype="<U32")
    rot_prov = np.full((T, J), Provenance.UNKNOWN, dtype="<U32")
    root_pos_prov = np.full((T,), Provenance.UNKNOWN, dtype="<U32")
    root_rot_prov = np.full((T,), Provenance.UNKNOWN, dtype="<U32")
    twist_obs = np.zeros((T, J), dtype=bool)

    # Resolve active part-edge mappings that exist in this observation
    active_part_maps = [
        (ch, pm)
        for ch, pm in mapping.all_part_mappings()
        if pm.source_part in obs.part_ids
    ]
    # Optional drop_parts for partial-missing simulation
    drop_parts = set(str(x) for x in (pol.get("drop_parts") or []))
    active_part_maps = [(ch, pm) for ch, pm in active_part_maps if pm.source_part not in drop_parts]

    E = len(active_part_maps)
    edge_ids: list[str] = []
    edge_parents = np.zeros((E,), dtype=np.int32)
    edge_children = np.zeros((E,), dtype=np.int32)
    bone_directions = np.full((T, E, 3), np.nan, dtype=np.float64)
    dir_mask = np.zeros((T, E), dtype=bool)
    dir_prov = np.full((T, E), Provenance.UNKNOWN, dtype="<U32")

    # Policies
    mode = str(pol.get("mode", "dense"))  # dense | sparse | partial_missing
    resampling_domain = str(pol.get("resampling_domain", "local_quat_slerp"))
    max_gap_s = pol.get("max_gap_s")
    root_policy = str(pol.get("root_policy", mapping.root_policy))
    unobserved_limb_policy = str(pol.get("unobserved_limb_policy", mapping.unobserved_limb_policy))
    assume_neutral_twist = bool(pol.get("assume_neutral_twist_for_lock", True))
    lock_derived_positions = bool(pol.get("lock_derived_positions", True))
    lock_directions = bool(pol.get("lock_directions", True))

    # Populate root according to root_policy
    if root_policy == "observed" and obs.root_positions is not None and obs.root_pos_valid is not None:
        r_res, r_val, r_pr = resample_positions(
            obs.timestamps,
            obs.root_positions[:, None, :],
            obs.root_pos_valid[:, None],
            dst_t,
            max_gap_s=max_gap_s,
        )
        root_positions = r_res[:, 0, :]
        root_pos_mask = r_val[:, 0].copy()
        root_pos_prov = r_pr[:, 0].copy()
    elif root_policy == "reference_pose":
        root_positions[:] = ref_root[None]
        root_pos_mask[:] = True
        root_pos_prov[:] = Provenance.ASSUMED
    elif root_policy == "unconstrained":
        root_positions[:] = np.nan
        root_pos_mask[:] = False
        root_pos_prov[:] = Provenance.UNKNOWN
    else:
        # Fallback for hold or missing observed root -> record ASSUMED
        root_positions[:] = ref_root[None]
        root_pos_mask[:] = (root_policy != "unconstrained")
        root_pos_prov[:] = Provenance.ASSUMED

    if root_policy == "observed" and obs.root_rotations is not None and obs.root_rot_valid is not None:
        rr_res, rr_val, rr_pr = resample_quaternions(
            obs.timestamps,
            obs.root_rotations[:, None, :],
            obs.root_rot_valid[:, None],
            dst_t,
            max_gap_s=max_gap_s,
        )
        root_rotations = rr_res[:, 0, :]
        root_rot_mask = rr_val[:, 0].copy()
        root_rot_prov = rr_pr[:, 0].copy()
    elif root_policy == "reference_pose":
        root_rotations[:] = ref_local_q[target.root_idx][None]
        root_rot_mask[:] = True
        root_rot_prov[:] = Provenance.ASSUMED
    else:
        root_rotations[:] = np.nan
        root_rot_mask[:] = False
        root_rot_prov[:] = Provenance.UNKNOWN

    # Track which joints are directly driven by active observations
    driven_rot_joints: set[int] = set()
    driven_pos_joints: set[int] = set()
    derived_local_q_full: Optional[np.ndarray] = None
    derived_joint_valid_full = np.zeros((T, J), dtype=bool)

    # Branch A: Part-direction observations (DancingBox split-BBox)
    if E > 0 and obs.part_directions is not None and obs.direction_valid is not None:
        src_dirs_mapped = np.full((obs.num_frames, E, 3), np.nan, dtype=np.float64)
        src_valid_mapped = np.zeros((obs.num_frames, E), dtype=bool)
        for e, (ch, pm) in enumerate(active_part_maps):
            p_idx = target.joint_index(pm.target_parent)
            c_idx = target.joint_index(pm.target_child)
            edge_ids.append(f"{pm.target_parent}->{pm.target_child}")
            edge_parents[e] = p_idx
            edge_children[e] = c_idx
            driven_rot_joints.add(p_idx)
            driven_pos_joints.add(p_idx)
            driven_pos_joints.add(c_idx)

            k = obs.part_index(pm.source_part)
            d_raw = obs.part_directions[:, k, :]
            d_cal = _apply_part_direction_calibration(d_raw, pm.direction_sign, pm.calibration_rotation_wxyz)
            # Frame conversion into target skeleton frame
            d_tgt = transform_vectors(d_cal, obs.frame_spec, target.frame_spec)
            finite_nz = np.all(np.isfinite(d_tgt), axis=-1) & (np.linalg.norm(d_tgt, axis=-1) > 1e-8)
            d_tgt_u = d_tgt.copy()
            d_tgt_u[finite_nz] = unit(d_tgt[finite_nz])
            src_dirs_mapped[:, e, :] = d_tgt_u
            src_valid_mapped[:, e] = obs.direction_valid[:, k] & finite_nz
            if automatic and obs.provenance_part is not None:
                src_valid_mapped[:, e] &= ~np.isin(obs.provenance_part[:, k], [
                    Provenance.OCCLUDED_INTERP, Provenance.UNKNOWN, Provenance.ASSUMED])
            if automatic and obs.confidence_kind == ConfidenceKind.CALIBRATED_PROB and obs.confidence_part is not None:
                src_valid_mapped[:, e] &= obs.confidence_part[:, k] >= float(pol.get("min_direction_confidence", 0.5))

        # Always compute resampled directions & exact/resampled/occluded provenance
        res_dirs, res_dir_valid, res_dir_prov = resample_directions(
            obs.timestamps,
            src_dirs_mapped,
            src_valid_mapped,
            dst_t,
            max_gap_s=max_gap_s,
        )
        bone_directions = res_dirs
        dir_prov = res_dir_prov

        if resampling_domain == "local_quat_slerp":
            # Exact historical M5 recipe: solve minimal-arc Swing at observed MoCap frames, then SLERP local quats to target FPS!
            src_q, src_j_valid, _ = solve_direction_swing_rotations(
                src_dirs_mapped,
                src_valid_mapped,
                edge_parents,
                edge_children,
                target,
                base_local_rotations=ref_local_q,
            )
            # Every joint that wasn't overridden has constant ref_local_q; mark all active driven joints + children valid where their edge(s) valid
            src_q_valid_all = np.ones((obs.num_frames, J), dtype=bool)
            for e in range(E):
                p_j = int(edge_parents[e])
                c_j = int(edge_children[e])
                src_q_valid_all[:, p_j] &= src_valid_mapped[:, e]
                # Distal edge local rot depends on BOTH proximal & distal edges if proximal is also driven
                parent_of_p = int(target.parents[p_j])
                if parent_of_p in driven_rot_joints:
                    # Find parent edge
                    for e2 in range(E):
                        if int(edge_parents[e2]) == parent_of_p and int(edge_children[e2]) == p_j:
                            src_q_valid_all[:, p_j] &= src_valid_mapped[:, e2]
                _ = c_j

            res_q, res_q_valid, _ = resample_quaternions(
                obs.timestamps,
                src_q,
                src_q_valid_all,
                dst_t,
                max_gap_s=max_gap_s,
            )
            derived_local_q_full = res_q
            for e in range(E):
                p_j = int(edge_parents[e])
                derived_joint_valid_full[:, p_j] = res_q_valid[:, p_j]
        elif resampling_domain == "direction_slerp":
            res_q, res_j_valid, _ = solve_direction_swing_rotations(
                res_dirs,
                res_dir_valid,
                edge_parents,
                edge_children,
                target,
                base_local_rotations=ref_local_q,
            )
            derived_local_q_full = res_q
            derived_joint_valid_full = res_j_valid
        else:
            raise ValueError(f"Unsupported resampling_domain: {resampling_domain!r}")

        # Populate reference pose for non-driven joints, derived Swing rotations for driven joints
        full_q_for_fk = np.tile(ref_local_q[None], (T, 1, 1))
        for j in range(J):
            if j in driven_rot_joints:
                v_j = derived_joint_valid_full[:, j] & np.all(np.isfinite(derived_local_q_full[:, j]), axis=-1)
                full_q_for_fk[v_j, j] = derived_local_q_full[v_j, j]
                local_rotations[v_j, j] = derived_local_q_full[v_j, j]
                rot_prov[v_j, j] = Provenance.GEOMETRIC_DERIVED
                twist_obs[:, j] = False  # Minimal-arc Swing NEVER observes axial twist!
            else:
                if unobserved_limb_policy == "reference_pose":
                    local_rotations[:, j] = ref_local_q[j][None]
                    rot_prov[:, j] = Provenance.ASSUMED
                    rot_mask[:, j] = True
                else:
                    local_rotations[:, j] = np.nan
                    rot_prov[:, j] = Provenance.UNKNOWN
                    rot_mask[:, j] = False

        # Compute target-bone-length derived positions via FK strictly where valid
        r_for_fk = np.where(np.all(np.isfinite(root_positions), axis=-1, keepdims=True), root_positions, ref_root[None])
        fk_pos_full, _ = forward_kinematics(full_q_for_fk, r_for_fk, target)

        for j in range(J):
            if j in driven_pos_joints:
                # Joint position is geometrically derived if all ancestor edges in driven set are valid at t
                v_p = np.ones((T,), dtype=bool)
                cur = j
                while cur >= 0:
                    par = int(target.parents[cur])
                    if par in driven_rot_joints:
                        v_p &= derived_joint_valid_full[:, par]
                    cur = par
                positions[v_p, j] = fk_pos_full[v_p, j]
                pos_prov[v_p, j] = Provenance.GEOMETRIC_DERIVED
            elif j == target.root_idx:
                positions[root_pos_mask, j] = root_positions[root_pos_mask]
                pos_prov[:, j] = root_pos_prov
                pos_mask[:, j] = root_pos_mask
            else:
                if unobserved_limb_policy == "reference_pose":
                    positions[:, j] = ref_gpos[j][None]
                    pos_prov[:, j] = Provenance.ASSUMED
                    pos_mask[:, j] = True
                else:
                    positions[:, j] = np.nan
                    pos_prov[:, j] = Provenance.UNKNOWN
                    pos_mask[:, j] = False

        # Apply direction & derived rotation/position masks before keyframe/gap slicing
        if lock_directions:
            dir_mask = res_dir_valid.copy()
        if assume_neutral_twist:
            for j in driven_rot_joints:
                rot_mask[:, j] = derived_joint_valid_full[:, j]
        if lock_derived_positions:
            for j in driven_pos_joints:
                pos_mask[:, j] = (pos_prov[:, j] == Provenance.GEOMETRIC_DERIVED)

        # Ensure root rotation mask matches root_rot_mask on root_idx
        local_rotations[root_rot_mask, target.root_idx] = root_rotations[root_rot_mask]
        rot_prov[:, target.root_idx] = root_rot_prov
        rot_mask[:, target.root_idx] = root_rot_mask

    # Branch B: Direct source joint-pose observations (sparse pose / MoCapAnything V2)
    elif obs.num_joints > 0:
        if mapping.joint_mappings:
            j_pairs = [(jm.source_joint, jm.target_joint, jm.map_position, jm.map_rotation) for jm in mapping.joint_mappings]
        else:
            # Identity-by-ID mapping for direct same-skeleton pose sequences
            j_pairs = [
                (jid, jid, True, True)
                for jid in obs.joint_ids
                if target.has_joint(jid)
            ]

        if obs.joint_rotations is not None and obs.joint_rot_valid is not None:
            src_q_all = obs.joint_rotations
            # Transform rotations if coordinate frames differ
            if obs.frame_spec.up != target.frame_spec.up or obs.frame_spec.forward != target.frame_spec.forward:
                src_q_all = mat_to_quat(transform_rotations(quat_to_mat(src_q_all), obs.frame_spec, target.frame_spec))
            res_q_j, res_qv_j, res_qp_j = resample_quaternions(
                obs.timestamps, src_q_all, obs.joint_rot_valid, dst_t, max_gap_s=max_gap_s
            )
            for sj, tj, _, use_rot in j_pairs:
                if not use_rot or sj not in obs.joint_ids:
                    continue
                si = obs.joint_index(sj)
                ti = target.joint_index(tj)
                driven_rot_joints.add(ti)
                v = res_qv_j[:, si]
                local_rotations[v, ti] = res_q_j[v, si]
                rot_mask[v, ti] = True
                rot_prov[:, ti] = res_qp_j[:, si]
                # True 3D joint rotation input observes axial twist!
                twist_obs[v, ti] = True

        if obs.joint_positions is not None and obs.joint_pos_valid is not None:
            res_p_j, res_pv_j, res_pp_j = resample_positions(
                obs.timestamps, obs.joint_positions, obs.joint_pos_valid, dst_t, max_gap_s=max_gap_s
            )
            for sj, tj, use_pos, _ in j_pairs:
                if not use_pos or sj not in obs.joint_ids:
                    continue
                si = obs.joint_index(sj)
                ti = target.joint_index(tj)
                driven_pos_joints.add(ti)
                v = res_pv_j[:, si]
                positions[v, ti] = res_p_j[v, si]
                pos_mask[v, ti] = True
                pos_prov[:, ti] = res_pp_j[:, si]

        # Fill unmapped joints per unobserved_limb_policy
        for j in range(J):
            if j not in driven_rot_joints and unobserved_limb_policy == "reference_pose":
                local_rotations[:, j] = ref_local_q[j][None]
                rot_mask[:, j] = True
                rot_prov[:, j] = Provenance.ASSUMED
            if j not in driven_pos_joints and unobserved_limb_policy == "reference_pose":
                positions[:, j] = ref_gpos[j][None]
                pos_mask[:, j] = True
                pos_prov[:, j] = Provenance.ASSUMED

        # Sync root with root_idx if observed in joints
        if target.root_idx in driven_pos_joints and not np.any(root_pos_mask):
            root_positions = positions[:, target.root_idx].copy()
            root_pos_mask = pos_mask[:, target.root_idx].copy()
            root_pos_prov = pos_prov[:, target.root_idx].copy()
        if target.root_idx in driven_rot_joints and not np.any(root_rot_mask):
            root_rotations = local_rotations[:, target.root_idx].copy()
            root_rot_mask = rot_mask[:, target.root_idx].copy()
            root_rot_prov = rot_prov[:, target.root_idx].copy()

    # Determine valid frames across active observations (for sparse keyframe selection)
    if E > 0:
        valid_frames = np.all(dir_prov != Provenance.OCCLUDED_INTERP, axis=1) & np.all(dir_prov != Provenance.UNKNOWN, axis=1)
    elif driven_rot_joints:
        rj = sorted(driven_rot_joints)
        valid_frames = np.all(rot_mask[:, rj], axis=1)
    elif driven_pos_joints:
        pj = sorted(driven_pos_joints)
        valid_frames = np.all(pos_mask[:, pj], axis=1)
    else:
        valid_frames = np.ones((T,), dtype=bool)

    kf_warnings: list[str] = []
    if mode == "sparse":
        kf_cfg = pol.get("keyframes") or {}
        explicit_idx = kf_cfg.get("indices")
        if explicit_idx is None and "timestamps" in kf_cfg:
            explicit_idx = [int(np.argmin(np.abs(dst_t - float(t_val)))) for t_val in kf_cfg["timestamps"]]
        win_cfg = kf_cfg.get("window") or pol.get("window")
        keyframe_ids, kf_warnings = select_sparse_keyframes(
            T,
            valid_frames=valid_frames,
            explicit_indices=explicit_idx,
            stride=kf_cfg.get("stride", 8 if explicit_idx is None else None),
            include_last=bool(kf_cfg.get("include_last", True)),
            extra_indices=kf_cfg.get("extra_indices"),
            window=tuple(win_cfg) if win_cfg is not None else None,
            allow_invalid_fallback=bool(kf_cfg.get("allow_invalid_fallback", False)),
        )
        # Apply sparse frame mask: unmasked frames MUST NOT leak hidden observed values!
        kf_frame_mask = np.zeros((T,), dtype=bool)
        kf_frame_mask[keyframe_ids] = True
        hidden_f = ~kf_frame_mask

        # Zero-leakage sanitization on hidden frames for active/driven DOFs (and all DOFs if full_body_sparse)
        full_body_sparse = bool(pol.get("full_body_sparse", False))
        if full_body_sparse:
            pos_mask[hidden_f, :] = False
            rot_mask[hidden_f, :] = False
            dir_mask[hidden_f, :] = False
            root_pos_mask[hidden_f] = False
            root_rot_mask[hidden_f] = False
            positions[hidden_f, :] = np.nan
            local_rotations[hidden_f, :] = np.nan
            bone_directions[hidden_f, :] = np.nan
            root_positions[hidden_f] = np.nan
            root_rotations[hidden_f] = np.nan
            pos_prov[hidden_f, :] = Provenance.UNKNOWN
            rot_prov[hidden_f, :] = Provenance.UNKNOWN
            dir_prov[hidden_f, :] = Provenance.UNKNOWN
            root_pos_prov[hidden_f] = Provenance.UNKNOWN
            root_rot_prov[hidden_f] = Provenance.UNKNOWN
            twist_obs[hidden_f, :] = False
        else:
            # Mask driven limbs on hidden frames while keeping explicit ASSUMED reference pose if configured
            dir_mask[hidden_f, :] = False
            bone_directions[hidden_f, :] = np.nan
            dir_prov[hidden_f, :] = Provenance.UNKNOWN
            for j in driven_rot_joints:
                rot_mask[hidden_f, j] = False
                local_rotations[hidden_f, j] = np.nan
                rot_prov[hidden_f, j] = Provenance.UNKNOWN
                twist_obs[hidden_f, j] = False
            for j in driven_pos_joints:
                pos_mask[hidden_f, j] = False
                positions[hidden_f, j] = np.nan
                pos_prov[hidden_f, j] = Provenance.UNKNOWN
            if root_policy == "observed":
                root_pos_mask[hidden_f] = False
                root_positions[hidden_f] = np.nan
                root_pos_prov[hidden_f] = Provenance.UNKNOWN
                root_rot_mask[hidden_f] = False
                root_rotations[hidden_f] = np.nan
                root_rot_prov[hidden_f] = Provenance.UNKNOWN
    else:
        keyframe_ids = np.where(valid_frames)[0].astype(np.int32)

    # Optional gap masking for partial_missing / occlusion simulation
    gap_window = pol.get("gap_window")
    if gap_window is not None:
        glo, ghi = int(gap_window[0]), int(gap_window[1])
        gap_joints = pol.get("gap_joints")  # None => all driven joints
        g_slice = slice(max(0, glo), min(T, ghi))
        if gap_joints is None:
            dir_mask[g_slice, :] = False
            bone_directions[g_slice, :] = np.nan
            dir_prov[g_slice, :] = Provenance.UNKNOWN
            for j in driven_rot_joints:
                rot_mask[g_slice, j] = False
                local_rotations[g_slice, j] = np.nan
                rot_prov[g_slice, j] = Provenance.UNKNOWN
                twist_obs[g_slice, j] = False
            for j in driven_pos_joints:
                pos_mask[g_slice, j] = False
                positions[g_slice, j] = np.nan
                pos_prov[g_slice, j] = Provenance.UNKNOWN
        else:
            gj_idxs = {target.joint_index(jid) for jid in gap_joints if target.has_joint(jid)}
            for j in gj_idxs:
                rot_mask[g_slice, j] = False
                local_rotations[g_slice, j] = np.nan
                rot_prov[g_slice, j] = Provenance.UNKNOWN
                twist_obs[g_slice, j] = False
                pos_mask[g_slice, j] = False
                positions[g_slice, j] = np.nan
                pos_prov[g_slice, j] = Provenance.UNKNOWN
            for e in range(E):
                if int(edge_parents[e]) in gj_idxs or int(edge_children[e]) in gj_idxs:
                    dir_mask[g_slice, e] = False
                    bone_directions[g_slice, e] = np.nan
                    dir_prov[g_slice, e] = Provenance.UNKNOWN

    # Optional window slicing (e.g., 60-frame model window [win_lo, win_hi])
    window = pol.get("window")
    if window is not None and bool(pol.get("slice_to_window", False)):
        wlo, whi = int(window[0]), int(window[1])
        sl = slice(wlo, whi)
        dst_t = dst_t[sl]
        dst_src_ids = dst_src_ids[sl]
        positions = positions[sl]
        local_rotations = local_rotations[sl]
        bone_directions = bone_directions[sl]
        root_positions = root_positions[sl]
        root_rotations = root_rotations[sl]
        pos_mask = pos_mask[sl]
        rot_mask = rot_mask[sl]
        dir_mask = dir_mask[sl]
        root_pos_mask = root_pos_mask[sl]
        root_rot_mask = root_rot_mask[sl]
        pos_prov = pos_prov[sl]
        rot_prov = rot_prov[sl]
        dir_prov = dir_prov[sl]
        root_pos_prov = root_pos_prov[sl]
        root_rot_prov = root_rot_prov[sl]
        twist_obs = twist_obs[sl]
        keyframe_ids = keyframe_ids[(keyframe_ids >= wlo) & (keyframe_ids < whi)] - wlo

    if automatic:
        # A distal observation alone cannot pin an absolute position, nor a
        # local rotation relative to an unseen moving parent.
        by_part = {pm.source_part: e for e, (_, pm) in enumerate(active_part_maps)}
        for chain in mapping.chains:
            # An entirely inactive chain follows the explicit reference/free
            # policy. Only active chains have visibility-dependent FK slots.
            if not any(pm.source_part in by_part for pm in chain.parts):
                continue
            visible = np.ones(len(dir_mask), dtype=bool)
            for part in chain.parts:
                p = target.joint_index(part.target_parent)
                c = target.joint_index(part.target_child)
                e = by_part.get(part.source_part)
                if e is None:
                    visible[:] = False
                else:
                    visible &= dir_mask[:, e]
                rot_mask[:, p] &= visible
                pos_mask[:, c] &= visible
        for j in driven_pos_joints:
            valid = np.zeros(len(dir_mask), dtype=bool)
            for e in range(E):
                if j in (edge_parents[e], edge_children[e]):
                    valid |= dir_mask[:, e]
            pos_mask[:, j] &= valid
        positions[~pos_mask] = np.nan
        local_rotations[~rot_mask] = np.nan
        bone_directions[~dir_mask] = np.nan

    # Normalize hemisphere on all masked rotations
    for j in range(J):
        vj = rot_mask[:, j]
        if int(vj.sum()) >= 2:
            local_rotations[vj, j] = make_quat_hemisphere_continuous(local_rotations[vj, j])

    cond = MotionCondition(
        timestamps=dst_t,
        fps=target_fps,
        source_frame_ids=dst_src_ids,
        skeleton=target,
        positions=positions,
        local_rotations=local_rotations,
        edge_ids=edge_ids,
        edge_parents=edge_parents,
        edge_children=edge_children,
        bone_directions=bone_directions,
        root_positions=root_positions,
        root_rotations=root_rotations,
        pos_mask=pos_mask,
        rot_mask=rot_mask,
        dir_mask=dir_mask,
        root_pos_mask=root_pos_mask,
        root_rot_mask=root_rot_mask,
        pos_provenance=pos_prov,
        rot_provenance=rot_prov,
        dir_provenance=dir_prov,
        root_pos_provenance=root_pos_prov,
        root_rot_provenance=root_rot_prov,
        twist_observable=twist_obs,
        keyframe_ids=keyframe_ids,
        confidence_kind=ConfidenceKind.UNKNOWN,
        action_description=pol.get("action_description"),
        mapping_ref={
            **({"automatic": mapping.metadata} if automatic else {}),
            "mapping_id": mapping.mapping_id,
            "source_proxy": mapping.source_proxy,
            "target_skeleton": mapping.target_skeleton,
            "active_edges": list(edge_ids),
            "driven_rot_joint_ids": [target.joint_ids[j] for j in sorted(driven_rot_joints)],
            "driven_pos_joint_ids": [target.joint_ids[j] for j in sorted(driven_pos_joints)],
        },
        policy={
            "mode": mode,
            "resampling_domain": resampling_domain,
            "root_policy": root_policy,
            "unobserved_limb_policy": unobserved_limb_policy,
            "assume_neutral_twist_for_lock": assume_neutral_twist,
            "lock_derived_positions": lock_derived_positions,
            "lock_directions": lock_directions,
            "reference_pose": str(pol.get("reference_pose", mapping.reference_pose_config.get("default", "rest"))),
            "window": list(window) if window is not None else None,
            "slice_to_window": bool(pol.get("slice_to_window", False)),
            "keyframe_warnings": kf_warnings,
        },
        source_observation_ref={
            **dict(obs.source_ref),
            "observation_summary": obs.summary(),
        },
        metadata={
            "reference_root_position": ref_root.tolist(),
            "reference_local_rotations": ref_local_q.tolist(),
        },
    )
    validate_condition(cond)
    return cond
