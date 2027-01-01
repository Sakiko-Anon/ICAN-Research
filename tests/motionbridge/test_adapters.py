"""Pure-CPU dry-run unit tests for UniMate (HML-12) and TopX (KTJD-17) backend adapters."""

from __future__ import annotations

import numpy as np
import pytest

from motionbridge.backends.topx import TopXAdapter, build_topx_ktjd_mask
from motionbridge.backends.unimate import UniMateAdapter, build_hml_child_slot_map, build_unimate_hml_mask
from motionbridge.geometry.rotations import unit
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.observation import MotionObservation, Provenance
from motionbridge.schema.validation import ValidationError


def _make_sample_obs(num_frames: int = 60) -> MotionObservation:
    ts = np.arange(num_frames, dtype=np.float64) / 30.0
    ang = np.linspace(0.0, 1.0, num_frames)
    dirs = np.zeros((num_frames, 2, 3), dtype=np.float64)
    dirs[:, 0] = unit(np.stack([np.sin(ang), -np.cos(ang), np.zeros(num_frames)], axis=-1))
    dirs[:, 1] = unit(np.stack([np.sin(ang + 0.2), -np.cos(ang + 0.2), np.zeros(num_frames)], axis=-1))
    return MotionObservation(
        timestamps=ts,
        source_frame_ids=np.arange(num_frames, dtype=np.int64),
        part_ids=["left_upper_arm", "left_forearm"],
        part_directions=dirs,
        direction_valid=np.ones((num_frames, 2), dtype=bool),
        provenance_part=np.full((num_frames, 2), Provenance.OBSERVED),
    )


def test_unimate_adapter_dry_run_dense_and_sparse_hml_slots(
    xbot_skeleton, simple_test_proxy, simple_test_mapping
):
    obs = _make_sample_obs(60)
    adapter = UniMateAdapter()

    # 1. Dense condition: verify dynamic multi-child HML slot locking (Hips -> 3 children, LeftArm -> LeftForeArm)
    cond_dense = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={"mode": "dense", "target_fps": 30.0, "reference_pose": "standing"},
    )
    prep_dense = adapter.prepare_inputs(cond_dense, build_initial_pose(cond_dense, method="pchip"))
    assert prep_dense["feature_shape"] == [1, 71, 12, 60]
    assert prep_dense["vel_channel_locked_count"] == 0  # Zero velocity leakage!
    assert prep_dense["n_feat_valid"] == 60
    assert prep_dense["n_encoded_poses"] == 61  # duplicate_last policy

    # Check Hips multi-child slots dynamically by joint ID (no hardcoded ints!)
    hips_idx = xbot_skeleton.joint_index("mixamorig:Hips")
    hips_children = build_hml_child_slot_map(xbot_skeleton.parents)[hips_idx]
    assert len(hips_children) == 3
    hml_mask = prep_dense["hml_mask"]
    for c in hips_children:
        assert bool(np.all(hml_mask[0, c, 3:9, :60]))  # All 3 Hips child slots locked!

    # LeftArm rotation is stored in LeftForeArm slot; LeftForeArm rotation in LeftHand slot
    lfore_idx = xbot_skeleton.joint_index("mixamorig:LeftForeArm")
    lhand_idx = xbot_skeleton.joint_index("mixamorig:LeftHand")
    assert bool(np.all(hml_mask[0, lfore_idx, 3:9, :60]))
    assert bool(np.all(hml_mask[0, lhand_idx, 3:9, :60]))

    # Direction-only twist warning must be present
    assert any("neutral axial twist" in w for w in prep_dense["warnings"])

    # 2. Sparse condition: only keyframe timestamps locked on driven limbs; velocities still 0!
    kfs = [0, 8, 16, 24, 32, 40, 48, 56, 59]
    cond_sparse = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={
            "mode": "sparse",
            "target_fps": 30.0,
            "reference_pose": "standing",
            "keyframes": {"indices": kfs},
            "full_body_sparse": True,
        },
    )
    prep_sparse = adapter.prepare_inputs(cond_sparse, build_initial_pose(cond_sparse, method="pchip"))
    sm = prep_sparse["hml_mask"]
    assert prep_sparse["vel_channel_locked_count"] == 0
    for t in range(60):
        if t in kfs:
            assert bool(np.all(sm[0, lfore_idx, 3:9, t]))
        else:
            assert not bool(np.any(sm[0, lfore_idx, 3:9, t]))

    # 3. Explicit 60 vs 61 vs >61 frame contracts
    obs61 = _make_sample_obs(61)
    cond61 = build_motion_condition(obs61, simple_test_proxy, xbot_skeleton, simple_test_mapping)
    with pytest.raises(ValidationError) as exc61:
        build_unimate_hml_mask(cond61, tail_frame_policy="duplicate_last")
    assert exc61.value.code == "AMBIGUOUS_61_FRAME_TAIL"
    audit61 = build_unimate_hml_mask(cond61, tail_frame_policy="exact_61")
    assert audit61["n_feat_valid"] == 60 and audit61["n_encoded_poses"] == 61

    obs90 = _make_sample_obs(90)
    cond90 = build_motion_condition(obs90, simple_test_proxy, xbot_skeleton, simple_test_mapping)
    with pytest.raises(ValidationError) as exc90:
        build_unimate_hml_mask(cond90)
    assert exc90.value.code == "UNSUPPORTED_WINDOW_LENGTH"


def test_topx_adapter_dry_run_dense_sparse_and_limits(
    xbot_skeleton, simple_test_proxy, simple_test_mapping, dual_wing_rig
):
    obs = _make_sample_obs(60)
    adapter = TopXAdapter()

    # 1. Dense condition
    cond_dense = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={"mode": "dense", "target_fps": 30.0, "reference_pose": "standing"},
    )
    prep_dense = adapter.prepare_inputs(
        cond_dense,
        build_initial_pose(cond_dense, method="pchip"),
        options={"t_start": 0.75, "steps": 50},
    )
    assert prep_dense["feature_shape"] == [60, 52, 17]
    assert prep_dense["i_start"] == 38  # round(0.75 * 50) = 38 (exact historical quantization!)
    assert abs(prep_dense["t_start_actual"] - 38 / 50) < 1e-12
    assert prep_dense["vel_channel_locked_count"] == 0
    assert any("neutral axial twist" in w for w in prep_dense["warnings"])
    # Missing joint_sem gives clear preparation hint rather than crashing dry-run
    assert prep_dense["semantic_audit"]["joint_sem_status"] == "MISSING"
    assert "LLM2Vec-Meta-Llama-3-8B-Instruct" in prep_dense["semantic_audit"]["preparation_hint"]

    # 2. Sparse condition: check per-frame mask accuracy
    kfs = [0, 8, 16, 24, 32, 40, 48, 56, 59]
    cond_sparse = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={
            "mode": "sparse",
            "target_fps": 30.0,
            "reference_pose": "standing",
            "keyframes": {"indices": kfs},
            "full_body_sparse": True,
        },
    )
    prep_sparse = adapter.prepare_inputs(cond_sparse)
    km = prep_sparse["ktjd_mask"]
    arm_idx = xbot_skeleton.joint_index("mixamorig:LeftArm")
    for t in range(60):
        assert bool(np.all(km[t, arm_idx, 3:9])) == (t in kfs)
        assert bool(np.all(km[t, arm_idx, 0:3])) == (t in kfs)

    # 3. Position-only without rotation emits Direct-FK decoupling warning
    cond_pos_only = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={
            "mode": "dense",
            "target_fps": 30.0,
            "assume_neutral_twist_for_lock": False,
            "lock_derived_positions": True,
        },
    )
    audit_po = build_topx_ktjd_mask(cond_pos_only)
    assert any("Direct–FK" in w or "decouples" in w for w in audit_po["warnings"])

    # 4. Sequence > 240 frames rejected explicitly
    obs250 = _make_sample_obs(250)
    cond250 = build_motion_condition(obs250, simple_test_proxy, xbot_skeleton, simple_test_mapping)
    with pytest.raises(ValidationError) as exc250:
        build_topx_ktjd_mask(cond250)
    assert exc250.value.code == "UNSUPPORTED_SEQUENCE_LENGTH"

    # 5. Non-XBot synthetic rig works cleanly in dry-run (no hardcoded 52!)
    w_skel, w_proxy, w_map = dual_wing_rig
    w_obs = MotionObservation(
        timestamps=np.arange(10, dtype=np.float64) / 10.0,
        source_frame_ids=np.arange(10, dtype=np.int64),
        part_ids=["left_outer", "right_outer"],
        part_directions=np.tile(np.array([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]]), (10, 1, 1)),
        direction_valid=np.ones((10, 2), dtype=bool),
        provenance_part=np.full((10, 2), Provenance.OBSERVED),
        frame_spec=w_proxy.frame_spec,
    )
    w_cond = build_motion_condition(w_obs, w_proxy, w_skel, w_map, policy={"mode": "dense", "target_fps": 10.0})
    w_topx = adapter.prepare_inputs(w_cond)
    assert w_topx["feature_shape"] == [10, 5, 17]
    w_uni = UniMateAdapter().prepare_inputs(w_cond)
    assert w_uni["feature_shape"] == [1, 71, 12, 60]
