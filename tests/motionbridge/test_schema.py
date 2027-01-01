"""Unit tests for schema roundtrip, serialization (no pickle), and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.io.bundle import (
    compute_bundle_sha256,
    load_condition_bundle,
    load_initial_pose_bundle,
    load_observation_bundle,
    load_result_bundle,
    save_condition_bundle,
    save_initial_pose_bundle,
    save_observation_bundle,
    save_result_bundle,
)
from motionbridge.io.pose import (
    load_mapping,
    load_proxy,
    load_skeleton,
    save_mapping,
    save_proxy,
    save_skeleton,
)
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.observation import MotionObservation, Provenance
from motionbridge.schema.validation import ValidationError, validate_condition, validate_observation


def test_config_roundtrip(tmp_path: Path, xbot_skeleton, simple_test_proxy, simple_test_mapping):
    sp = save_skeleton(xbot_skeleton, tmp_path / "skel.json")
    pp = save_proxy(simple_test_proxy, tmp_path / "proxy.yaml")
    mp = save_mapping(simple_test_mapping, tmp_path / "map.yaml")

    s2 = load_skeleton(sp)
    p2 = load_proxy(pp)
    m2 = load_mapping(mp)

    assert s2.skeleton_id == xbot_skeleton.skeleton_id
    assert s2.joint_ids == xbot_skeleton.joint_ids
    np.testing.assert_array_equal(s2.parents, xbot_skeleton.parents)
    np.testing.assert_allclose(s2.rest_offsets, xbot_skeleton.rest_offsets)
    np.testing.assert_allclose(s2.rest_local_rotations, xbot_skeleton.rest_local_rotations)
    assert p2.part_ids == simple_test_proxy.part_ids
    assert m2.mapping_id == simple_test_mapping.mapping_id
    assert len(m2.chains) == len(simple_test_mapping.chains)


def test_full_bundle_roundtrip_no_pickle(tmp_path: Path, xbot_skeleton, simple_test_proxy, simple_test_mapping):
    T = 15
    ts = np.arange(T, dtype=np.float64) / 30.0
    dirs = np.zeros((T, 2, 3), dtype=np.float64)
    dirs[:, 0] = [0.0, -1.0, 0.0]
    dirs[:, 1] = [1.0, 0.0, 0.0]
    valid = np.ones((T, 2), dtype=bool)
    valid[5:7, 1] = False
    prov = np.where(valid, Provenance.OBSERVED, Provenance.OCCLUDED_INTERP)

    obs = MotionObservation(
        timestamps=ts,
        source_frame_ids=np.arange(T, dtype=np.int64),
        part_ids=["left_upper_arm", "left_forearm"],
        part_directions=dirs,
        direction_valid=valid,
        provenance_part=prov,
    )
    obs_dir = save_observation_bundle(obs, tmp_path / "observation")
    obs_loaded = load_observation_bundle(obs_dir)
    assert obs_loaded.part_ids == obs.part_ids
    np.testing.assert_allclose(obs_loaded.timestamps, obs.timestamps)
    np.testing.assert_array_equal(obs_loaded.direction_valid, obs.direction_valid)
    np.testing.assert_array_equal(obs_loaded.provenance_part, obs.provenance_part)

    cond = build_motion_condition(
        obs_loaded,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={"mode": "dense", "reference_pose": "standing", "target_fps": 30.0},
    )
    cond_dir = save_condition_bundle(cond, tmp_path / "condition")
    sha1 = compute_bundle_sha256(cond_dir)
    cond_loaded = load_condition_bundle(cond_dir)
    assert sha1 == compute_bundle_sha256(cond_dir)
    assert cond_loaded.edge_ids == cond.edge_ids
    np.testing.assert_array_equal(cond_loaded.pos_mask, cond.pos_mask)
    np.testing.assert_array_equal(cond_loaded.rot_mask, cond.rot_mask)
    np.testing.assert_array_equal(cond_loaded.dir_mask, cond.dir_mask)
    np.testing.assert_array_equal(cond_loaded.twist_observable, cond.twist_observable)
    np.testing.assert_array_equal(cond_loaded.dir_provenance, cond.dir_provenance)

    init = build_initial_pose(cond_loaded, method="pchip", condition_sha256=sha1)
    init_dir = save_initial_pose_bundle(init, tmp_path / "initial_pose")
    init_loaded = load_initial_pose_bundle(init_dir)
    np.testing.assert_allclose(init_loaded.global_positions_fk, init.global_positions_fk)
    np.testing.assert_allclose(init_loaded.local_rotations, init.local_rotations)

    res = DeterministicBackend().generate(cond_loaded, initial_pose=init_loaded)
    res_dir = save_result_bundle(res, tmp_path / "result")
    res_loaded = load_result_bundle(res_dir)
    assert res_loaded.backend_name == "deterministic"
    np.testing.assert_allclose(res_loaded.global_positions_fk, res.global_positions_fk)
    np.testing.assert_allclose(res_loaded.local_rotations, res.local_rotations)

    # Confirm arrays.npz loads strictly with allow_pickle=False
    for d in (obs_dir, cond_dir, init_dir, res_dir):
        with np.load(d / "arrays.npz", allow_pickle=False) as z:
            assert len(z.files) > 0


def test_validation_rejects_nan_in_masked_and_invalid_twist(xbot_skeleton, simple_test_proxy, simple_test_mapping):
    obs = MotionObservation(
        timestamps=np.array([0.0, 0.1, 0.2]),
        source_frame_ids=np.array([0, 3, 6]),
        part_ids=["left_upper_arm"],
        part_directions=np.array([[[0.0, -1.0, 0.0]], [[np.nan, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]),
        direction_valid=np.array([[True], [True], [True]]),  # NaN marked valid -> must fail!
    )
    with pytest.raises(ValidationError) as exc:
        validate_observation(obs)
    assert exc.value.code == "NON_FINITE_MASKED_ENTRY"

    # Non-monotonic timestamps must fail
    obs_bad_t = MotionObservation(
        timestamps=np.array([0.0, 0.2, 0.1]),
        source_frame_ids=np.array([0, 6, 3]),
    )
    with pytest.raises(ValidationError) as exc2:
        validate_observation(obs_bad_t)
    assert exc2.value.code == "NON_MONOTONIC_TIMESTAMPS"

    # Claiming twist_observable=True on GEOMETRIC_DERIVED rotation must fail
    obs_ok = MotionObservation(
        timestamps=np.array([0.0, 0.1, 0.2]),
        source_frame_ids=np.array([0, 3, 6]),
        part_ids=["left_upper_arm"],
        part_directions=np.array([[[0.0, -1.0, 0.0]], [[0.5, -0.8660254, 0.0]], [[1.0, 0.0, 0.0]]]),
        direction_valid=np.array([[True], [True], [True]]),
    )
    cond = build_motion_condition(obs_ok, simple_test_proxy, xbot_skeleton, simple_test_mapping)
    arm_idx = xbot_skeleton.joint_index("mixamorig:LeftArm")
    cond.twist_observable[:, arm_idx] = True
    with pytest.raises(ValidationError) as exc3:
        validate_condition(cond)
    assert exc3.value.code == "INVALID_TWIST_CLAIM"
