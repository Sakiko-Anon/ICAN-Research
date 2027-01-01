"""Deterministic regression tests against historical Simple_Test M5/M6/M7 (3 representative clips)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.geometry.rotations import quat_geodesic_deg
from motionbridge.io.dancingbox import load_dancingbox_observation
from motionbridge.kinematics.fk import check_bone_lengths
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose

SIMPLE_TEST_EXP = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "mogen_comparison"
    / "20261220-simple-motion-comparison-r01"
)

REGRESSION_CASES = [
    ("standing-lifting_arm", "standing", [32, 92]),
    ("standing-leg-knee", "standing", [36, 96]),
    ("tpose-arms", "tpose", [64, 124]),
]


@pytest.mark.parametrize("video_name,ref_pose,win60", REGRESSION_CASES)
def test_deterministic_regression_vs_historical_m5_m6_m7(
    video_name: str,
    ref_pose: str,
    win60: list[int],
    xbot_skeleton,
    simple_test_proxy,
    simple_test_mapping,
):
    """Compare MotionBridge deterministic pipeline against historical M5 (Direct IK), M6 (SLERP), M7 (PCHIP).

    Acceptance criteria (Section 9.2):
      - FK RMS <= 1e-5 BU
      - Geodesic rotation error <= 1e-3 deg
      - Bone length max error <= 1e-6 BU
      - Exact frame count and root/non-target limb parity
    """
    mocap_dir = SIMPLE_TEST_EXP / "mocap" / video_name
    m5_npz = SIMPLE_TEST_EXP / "animations" / video_name / "M5_direct_ik" / "motion.npz"
    m6_npz = SIMPLE_TEST_EXP / "animations" / video_name / "M6_linear" / "motion.npz"
    m7_npz = SIMPLE_TEST_EXP / "animations" / video_name / "M7_smooth" / "motion.npz"
    if not (mocap_dir.is_dir() and m5_npz.is_file() and m6_npz.is_file() and m7_npz.is_file()):
        pytest.skip(f"Historical Simple_Test artifacts missing for {video_name}")

    exp_cfg = json.loads((SIMPLE_TEST_EXP / "config" / "experiment_config.json").read_text(encoding="utf-8"))
    stride = int(exp_cfg["sparse_keyframe_stride"])

    obs = load_dancingbox_observation(mocap_dir)
    backend = DeterministicBackend()

    # 1. M5 Direct IK regression (dense)
    cond_m5 = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={
            "mode": "dense",
            "target_fps": 30.0,
            "resampling_domain": "local_quat_slerp",
            "reference_pose": ref_pose,
            "root_policy": "reference_pose",
            "unobserved_limb_policy": "reference_pose",
        },
    )
    res_m5 = backend.generate(cond_m5, build_initial_pose(cond_m5, method="direct_ik"))
    hist_m5 = np.load(m5_npz, allow_pickle=False)

    assert res_m5.num_frames == len(hist_m5["global_positions"])
    fk_rms_m5 = float(np.sqrt(np.mean(np.sum((res_m5.global_positions_fk - hist_m5["global_positions"]) ** 2, axis=-1))))
    rot_err_m5 = float(np.mean(quat_geodesic_deg(res_m5.local_rotations, hist_m5["local_rotations"])))
    bl_m5 = check_bone_lengths(res_m5.global_positions_fk, xbot_skeleton)
    assert fk_rms_m5 <= 1e-5, f"{video_name} M5 FK RMS={fk_rms_m5}"
    assert rot_err_m5 <= 1e-3, f"{video_name} M5 rot err={rot_err_m5} deg"
    assert bl_m5["max_abs_err"] <= 1e-6

    # 2. M6 SLERP & M7 PCHIP regression (sparse stride-8 + window endpoints)
    cond_sparse = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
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
    hist_m6 = np.load(m6_npz, allow_pickle=False)
    hist_m7 = np.load(m7_npz, allow_pickle=False)

    # Verify identical sparse anchor selection!
    np.testing.assert_array_equal(cond_sparse.keyframe_ids, hist_m6["anchor_frames"])

    res_m6 = backend.generate(cond_sparse, build_initial_pose(cond_sparse, method="slerp"))
    fk_rms_m6 = float(np.sqrt(np.mean(np.sum((res_m6.global_positions_fk - hist_m6["global_positions"]) ** 2, axis=-1))))
    rot_err_m6 = float(np.mean(quat_geodesic_deg(res_m6.local_rotations, hist_m6["local_rotations"])))
    assert fk_rms_m6 <= 1e-5, f"{video_name} M6 FK RMS={fk_rms_m6}"
    assert rot_err_m6 <= 1e-3, f"{video_name} M6 rot err={rot_err_m6} deg"

    res_m7 = backend.generate(cond_sparse, build_initial_pose(cond_sparse, method="pchip"))
    fk_rms_m7 = float(np.sqrt(np.mean(np.sum((res_m7.global_positions_fk - hist_m7["global_positions"]) ** 2, axis=-1))))
    rot_err_m7 = float(np.mean(quat_geodesic_deg(res_m7.local_rotations, hist_m7["local_rotations"])))
    assert fk_rms_m7 <= 1e-5, f"{video_name} M7 FK RMS={fk_rms_m7}"
    assert rot_err_m7 <= 1e-3, f"{video_name} M7 rot err={rot_err_m7} deg"
