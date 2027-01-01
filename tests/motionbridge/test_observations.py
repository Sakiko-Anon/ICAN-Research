"""Unit tests for DancingBox reader, occlusion isolation, sparse pose reader, and MAV2 smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.io.dancingbox import load_dancingbox_observation
from motionbridge.io.pose import load_observation
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.mapping import MappingSpec
from motionbridge.schema.observation import ConfidenceKind, Provenance
from motionbridge.schema.rig import ProxySpec

SIMPLE_TEST_EXP = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "mogen_comparison"
    / "20261220-simple-motion-comparison-r01"
)


def test_dancingbox_reader_real_and_provenance():
    mocap_dir = SIMPLE_TEST_EXP / "mocap" / "standing-lifting_arm"
    if not mocap_dir.is_dir():
        pytest.skip("Simple_Test mocap directory not present locally")

    obs = load_dancingbox_observation(mocap_dir)
    assert obs.num_frames == 26
    assert obs.part_ids == ["torso", "left_upper_arm", "left_forearm"]
    assert obs.frame_spec.length_unit == "uncalibrated_pi3"
    assert obs.source_ref["root_translation_observed"] is False
    assert obs.root_pos_valid is None
    assert obs.part_rotations is None  # PCA BBox does not observe axial twist
    assert obs.confidence_kind == ConfidenceKind.UNCALIBRATED_HEURISTIC
    assert obs.confidence_part is None  # Never fabricates calibrated probability!
    assert obs.heuristic_quality_part is not None and np.all(np.isfinite(obs.heuristic_quality_part))
    assert obs.source_frame_ids[0] == 0 and obs.source_frame_ids[1] == 5


def test_missing_part_and_occlusion_isolation(tmp_path: Path, xbot_skeleton, simple_test_proxy, simple_test_mapping):
    """Invalid frames in one part must NEVER be counted as observed and must NOT contaminate other parts."""
    bbox_dir = tmp_path / "bbox_split"
    pi3_dir = tmp_path / "pi3_work"
    bbox_dir.mkdir()
    pi3_dir.mkdir()

    T = 6
    labels = ["torso", "left_upper_arm", "left_forearm"]
    axes_clean = np.tile(np.array([[[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]]), (T, 1, 1))
    centers_clean = np.zeros((T, 3, 3), dtype=np.float64)
    valid = np.ones((T, 3), dtype=bool)
    # Corrupt forearm at frame 2 & 3 only; upper arm stays 100% valid
    valid[2:4, 2] = False

    np.save(bbox_dir / "segment_axes_clean.npy", axes_clean)
    np.save(bbox_dir / "segment_centers_clean.npy", centers_clean)
    np.save(bbox_dir / "valid_mask.npy", valid)
    (bbox_dir / "mocap_summary.json").write_text(
        json.dumps({"n_mocap_frames": T, "labels": labels, "all_parts_coverage_pct": 66.67}),
        encoding="utf-8",
    )
    (pi3_dir / "frame_mapping.json").write_text(
        json.dumps({
            "n_mocap_frames": T,
            "total_source_frames": 16,
            "fps": 30.0,
            "source_indices": [0, 3, 6, 9, 12, 15],
            "timestamps_s": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        }),
        encoding="utf-8",
    )

    obs = load_dancingbox_observation(tmp_path)
    assert obs.direction_valid[2, 2] is np.bool_(False)
    assert obs.provenance_part[2, 2] == Provenance.OCCLUDED_INTERP  # NOT OBSERVED!
    assert obs.direction_valid[2, 1] is np.bool_(True)
    assert obs.provenance_part[2, 1] == Provenance.OBSERVED  # Upper arm uncontaminated!

    cond = build_motion_condition(
        obs,
        simple_test_proxy,
        xbot_skeleton,
        simple_test_mapping,
        policy={"mode": "dense", "target_fps": 30.0, "resampling_domain": "direction_slerp"},
    )
    e_upper = cond.edge_ids.index("mixamorig:LeftArm->mixamorig:LeftForeArm")
    e_fore = cond.edge_ids.index("mixamorig:LeftForeArm->mixamorig:LeftHand")
    assert bool(np.all(cond.dir_mask[:, e_upper]))  # Upper arm stays valid across all 16 frames!
    assert not bool(np.any(cond.dir_mask[4:12, e_fore]))  # Forearm occluded span not masked as valid!
    assert cond.dir_provenance[0, e_fore] == Provenance.OBSERVED
    assert cond.dir_provenance[1, e_fore] == Provenance.RESAMPLED
    assert cond.dir_provenance[6, e_fore] == Provenance.OCCLUDED_INTERP


def test_sparse_pose_json_and_mav2_smoke(tmp_path: Path, xbot_skeleton):
    """Test explicit sparse pose JSON fixture AND CPU smoke import of real MoCapAnything V2 motion.npz."""
    # 1. Explicit sparse pose JSON fixture (3 keyframes on a subset of joints)
    fixture = {
        "joint_ids": ["mixamorig:Hips", "mixamorig:LeftArm", "mixamorig:LeftForeArm"],
        "timestamps": [0.0, 0.5, 1.0],
        "fps": 30.0,
        "total_source_frames": 31,
        "joint_rotations": [
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 0.0], [0.92387953, 0.0, 0.0, 0.38268343], [1.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 0.0], [0.70710678, 0.0, 0.0, 0.70710678], [0.92387953, 0.0, 0.38268343, 0.0]],
        ],
        "root_positions": [
            xbot_skeleton.rest_global_positions[0].tolist(),
            (xbot_skeleton.rest_global_positions[0] + np.array([0.0, 0.05, 0.0])).tolist(),
            xbot_skeleton.rest_global_positions[0].tolist(),
        ],
    }
    fp = tmp_path / "sparse_pose.json"
    fp.write_text(json.dumps(fixture), encoding="utf-8")

    obs = load_observation(fp, source_type="pose_json")
    assert obs.num_frames == 3 and obs.num_joints == 3
    proxy = ProxySpec(proxy_id="sparse_pose_proxy", part_ids=["root_proxy"])
    mapping = MappingSpec(
        mapping_id="sparse_pose_identity",
        source_proxy="sparse_pose_proxy",
        target_skeleton=xbot_skeleton.skeleton_id,
        root_policy="observed",
        unobserved_limb_policy="reference_pose",
    )
    cond = build_motion_condition(obs, proxy, xbot_skeleton, mapping, policy={"mode": "dense", "target_fps": 30.0})
    assert cond.num_frames == 31
    # Direct joint rotation observations DO observe axial twist on observed joints!
    arm_idx = xbot_skeleton.joint_index("mixamorig:LeftArm")
    assert bool(cond.twist_observable[0, arm_idx])
    res = DeterministicBackend().generate(cond, build_initial_pose(cond, method="pchip"))
    assert res.num_frames == 31

    # 2. Real MoCapAnything V2 CPU smoke test (when local artifact exists)
    mav2_npz = SIMPLE_TEST_EXP / "animations" / "standing-lifting_arm" / "M4_mocapanything_v2" / "motion.npz"
    if mav2_npz.is_file():
        obs_m4 = load_observation(mav2_npz, source_type="mav2")
        assert obs_m4.num_frames == 129 and obs_m4.num_joints == 52
        cond_m4 = build_motion_condition(
            obs_m4, proxy, xbot_skeleton, mapping, policy={"mode": "dense", "target_fps": 30.0}
        )
        res_m4 = DeterministicBackend().generate(cond_m4, build_initial_pose(cond_m4, method="slerp"))
        assert res_m4.num_frames == 129
        assert np.all(np.isfinite(res_m4.global_positions_fk))
