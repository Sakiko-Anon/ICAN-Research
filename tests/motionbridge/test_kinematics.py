"""Unit tests for general kinematics, second synthetic rig, bone length stability, and zero leakage."""

from __future__ import annotations

import numpy as np

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.geometry.rotations import unit
from motionbridge.kinematics.fk import check_bone_lengths, forward_kinematics
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.observation import MotionObservation, Provenance


def test_second_synthetic_rig_non_identity_rest_and_bone_lengths(dual_wing_rig):
    """A completely different non-humanoid skeleton (dual-wing, non-BFS, non-identity rest_local_rotations,
    different bone lengths) must solve cleanly via config only, preserving exact rest pose and bone lengths."""
    skel, proxy, mapping = dual_wing_rig

    # 1. Zero-motion rest pose returns exact rest_global_positions
    gpos_rest, _ = forward_kinematics(
        skel.rest_local_rotations[None],
        skel.rest_global_positions[skel.root_idx : skel.root_idx + 1],
        skel,
    )
    assert float(np.max(np.abs(gpos_rest[0] - skel.rest_global_positions))) < 1e-12

    # 2. Flapping motion on both wings
    T = 20
    ts = np.arange(T, dtype=np.float64) / 20.0
    ang = np.sin(np.linspace(0.0, 2.0 * np.pi, T)) * 0.8
    dirs = np.zeros((T, 2, 3), dtype=np.float64)
    dirs[:, 0] = unit(np.stack([np.cos(ang), np.sin(ang), np.zeros(T)], axis=-1))
    dirs[:, 1] = unit(np.stack([-np.cos(ang), np.sin(ang), np.zeros(T)], axis=-1))

    obs = MotionObservation(
        timestamps=ts,
        source_frame_ids=np.arange(T, dtype=np.int64),
        part_ids=["left_outer", "right_outer"],
        part_directions=dirs,
        direction_valid=np.ones((T, 2), dtype=bool),
        provenance_part=np.full((T, 2), Provenance.OBSERVED),
        frame_spec=proxy.frame_spec,
    )
    cond = build_motion_condition(obs, proxy, skel, mapping, policy={"mode": "dense", "target_fps": 20.0})
    init = build_initial_pose(cond, method="pchip")
    res = DeterministicBackend().generate(cond, initial_pose=init)

    # Fixed bone length error <= 1e-6 (actually ~1e-15!)
    bl = check_bone_lengths(res.global_positions_fk, skel)
    assert bl["max_abs_err"] < 1e-12

    # Verify solved FK wing tip directions match observed directions to < 1e-6 deg!
    l_in, l_tip = skel.joint_index("wing_L_inner"), skel.joint_index("wing_L_tip")
    r_in, r_tip = skel.joint_index("wing_R_inner"), skel.joint_index("wing_R_tip")
    v_l = unit(res.global_positions_fk[:, l_tip] - res.global_positions_fk[:, l_in])
    v_r = unit(res.global_positions_fk[:, r_tip] - res.global_positions_fk[:, r_in])
    ang_err_l = np.degrees(np.arctan2(np.linalg.norm(np.cross(v_l, dirs[:, 0]), axis=-1), np.sum(v_l * dirs[:, 0], axis=-1)))
    ang_err_r = np.degrees(np.arctan2(np.linalg.norm(np.cross(v_r, dirs[:, 1]), axis=-1), np.sum(v_r * dirs[:, 1], axis=-1)))
    assert float(np.max(ang_err_l)) < 1e-10
    assert float(np.max(ang_err_r)) < 1e-10

    # Direction-only swing must report twist_observable == False everywhere
    assert not bool(np.any(cond.twist_observable))


def test_zero_hidden_frame_leakage(xbot_skeleton, simple_test_proxy, simple_test_mapping):
    """Tampering with hidden frames in the observation MUST produce bit-identical MotionCondition
    and MotionInitialPose (for both SLERP and PCHIP) when keyframes are fixed."""
    T = 30
    ts = np.arange(T, dtype=np.float64) / 30.0
    ang = np.linspace(0.0, 1.2, T)
    dirs_a = np.zeros((T, 2, 3), dtype=np.float64)
    dirs_a[:, 0] = unit(np.stack([np.sin(ang), -np.cos(ang), np.zeros(T)], axis=-1))
    dirs_a[:, 1] = unit(np.stack([np.sin(ang + 0.3), -np.cos(ang + 0.3), 0.1 * np.ones(T)], axis=-1))

    # Tamper wildly with ALL non-keyframe frames (keyframes = [0, 8, 16, 24, 29])
    kfs = [0, 8, 16, 24, 29]
    dirs_b = dirs_a.copy()
    rng = np.random.default_rng(999)
    for t in range(T):
        if t not in kfs:
            dirs_b[t, 0] = unit(rng.normal(size=3))
            dirs_b[t, 1] = unit(rng.normal(size=3))

    obs_a = MotionObservation(
        timestamps=ts,
        source_frame_ids=np.arange(T, dtype=np.int64),
        part_ids=["left_upper_arm", "left_forearm"],
        part_directions=dirs_a,
        direction_valid=np.ones((T, 2), dtype=bool),
        provenance_part=np.full((T, 2), Provenance.OBSERVED),
    )
    obs_b = MotionObservation(
        timestamps=ts,
        source_frame_ids=np.arange(T, dtype=np.int64),
        part_ids=["left_upper_arm", "left_forearm"],
        part_directions=dirs_b,
        direction_valid=np.ones((T, 2), dtype=bool),
        provenance_part=np.full((T, 2), Provenance.OBSERVED),
    )

    pol = {
        "mode": "sparse",
        "target_fps": 30.0,
        "reference_pose": "standing",
        "keyframes": {"indices": kfs},
        "full_body_sparse": True,
    }
    cond_a = build_motion_condition(obs_a, simple_test_proxy, xbot_skeleton, simple_test_mapping, pol)
    cond_b = build_motion_condition(obs_b, simple_test_proxy, xbot_skeleton, simple_test_mapping, pol)

    # Masks & masked values must be IDENTICAL; hidden entries must be NaN!
    np.testing.assert_array_equal(cond_a.rot_mask, cond_b.rot_mask)
    np.testing.assert_array_equal(cond_a.pos_mask, cond_b.pos_mask)
    np.testing.assert_array_equal(cond_a.dir_mask, cond_b.dir_mask)
    np.testing.assert_allclose(cond_a.local_rotations[cond_a.rot_mask], cond_b.local_rotations[cond_b.rot_mask], atol=0.0)
    np.testing.assert_allclose(cond_a.positions[cond_a.pos_mask], cond_b.positions[cond_b.pos_mask], atol=0.0)
    assert np.all(np.isnan(cond_a.positions[~cond_a.pos_mask]))
    assert np.all(np.isnan(cond_a.local_rotations[~cond_a.rot_mask]))

    for meth in ("slerp", "pchip"):
        init_a = build_initial_pose(cond_a, method=meth)
        init_b = build_initial_pose(cond_b, method=meth)
        np.testing.assert_allclose(init_a.global_positions_fk, init_b.global_positions_fk, atol=1e-15)
        np.testing.assert_allclose(init_a.local_rotations, init_b.local_rotations, atol=1e-15)
        np.testing.assert_allclose(init_a.root_positions, init_b.root_positions, atol=1e-15)
