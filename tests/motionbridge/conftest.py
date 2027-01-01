"""Shared pytest fixtures for MotionBridge CPU and regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionbridge.geometry.rotations import mat_to_quat
from motionbridge.io.pose import load_mapping, load_proxy, load_skeleton
from motionbridge.kinematics.fk import forward_kinematics
from motionbridge.schema.mapping import ChainMapping, MappingSpec, PartEdgeMapping
from motionbridge.schema.rig import FrameSpec, ProxySpec, SkeletonSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "motionbridge"
SIMPLE_TEST_EXP = REPO_ROOT / "experiments" / "mogen_comparison" / "20261220-simple-motion-comparison-r01"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def xbot_skeleton() -> SkeletonSpec:
    return load_skeleton(CONFIG_DIR / "xbot52_rig.json")


@pytest.fixture(scope="session")
def simple_test_proxy() -> ProxySpec:
    return load_proxy(CONFIG_DIR / "simple_test_proxy.json")


@pytest.fixture(scope="session")
def simple_test_mapping() -> MappingSpec:
    return load_mapping(CONFIG_DIR / "simple_test_xbot52_mapping.json")


@pytest.fixture(scope="session")
def dual_wing_rig() -> tuple[SkeletonSpec, ProxySpec, MappingSpec]:
    """Synthetic non-humanoid dual-wing skeleton with:
      - Different bone lengths (0.35, 0.55, 0.25, 0.45)
      - Non-identity rest_local_rotations (30 deg / -45 deg pre-rotations!)
      - Non-BFS joint ordering (root is at index 2, children appear before parents!)
    """
    # Logical tree:
    #   root_body (idx 2, parent -1)
    #     -> left_wing_inner (idx 4, parent 2) -> left_wing_tip (idx 0, parent 4)
    #     -> right_wing_inner (idx 1, parent 2) -> right_wing_tip (idx 3, parent 1)
    joint_ids = [
        "wing_L_tip",
        "wing_R_inner",
        "body_root",
        "wing_R_tip",
        "wing_L_inner",
    ]
    parents = np.array([4, 2, -1, 1, 2], dtype=np.int32)
    rest_offsets = np.array(
        [
            [0.55, 0.0, 0.0],   # wing_L_tip in wing_L_inner local frame
            [-0.25, 0.0, 0.0],  # wing_R_inner in body_root local frame
            [0.0, 1.2, 0.0],    # body_root global rest position
            [-0.45, 0.0, 0.0],  # wing_R_tip in wing_R_inner local frame
            [0.35, 0.0, 0.0],   # wing_L_inner in body_root local frame
        ],
        dtype=np.float64,
    )
    # Non-identity rest local rotations on body_root and inner wing joints!
    r_body = Rotation.from_euler("y", 15.0, degrees=True).as_matrix()
    r_l_in = Rotation.from_euler("z", 25.0, degrees=True).as_matrix()
    r_r_in = Rotation.from_euler("z", -35.0, degrees=True).as_matrix()
    rest_local_rot = np.stack(
        [
            np.array([1.0, 0.0, 0.0, 0.0]),
            mat_to_quat(r_r_in),
            mat_to_quat(r_body),
            np.array([1.0, 0.0, 0.0, 0.0]),
            mat_to_quat(r_l_in),
        ],
        axis=0,
    )
    # Construct temporary skeleton to compute exact rest_global_positions via FK
    tmp = SkeletonSpec(
        skeleton_id="dual_wing_synth",
        joint_ids=joint_ids,
        joint_names=joint_ids,
        parents=parents,
        rest_offsets=rest_offsets,
        rest_local_rotations=rest_local_rot,
        rest_global_positions=np.zeros((5, 3), dtype=np.float64),
        root_idx=2,
        frame_spec=FrameSpec(rest_convention="bind_local", length_unit="m"),
    )
    gpos, _ = forward_kinematics(rest_local_rot[None], rest_offsets[2:3], tmp)
    skel = SkeletonSpec(
        skeleton_id="dual_wing_synth",
        joint_ids=joint_ids,
        joint_names=joint_ids,
        parents=parents,
        rest_offsets=rest_offsets,
        rest_local_rotations=rest_local_rot,
        rest_global_positions=gpos[0],
        root_idx=2,
        frame_spec=FrameSpec(rest_convention="bind_local", length_unit="m"),
    )
    proxy = ProxySpec(
        proxy_id="wing_proxy",
        part_ids=["body", "left_inner", "left_outer", "right_inner", "right_outer"],
        connections=[
            ("body", "left_inner"),
            ("left_inner", "left_outer"),
            ("body", "right_inner"),
            ("right_inner", "right_outer"),
        ],
        topology_complete=True,
        frame_spec=FrameSpec(length_unit="m"),
    )
    mapping = MappingSpec(
        mapping_id="wing_proxy_to_dual_wing",
        source_proxy="wing_proxy",
        target_skeleton="dual_wing_synth",
        chains=[
            ChainMapping(
                role="left_wing",
                anchor_type="reference_pose",
                anchor_joint="wing_L_inner",
                parts=[
                    PartEdgeMapping(
                        source_part="left_outer",
                        target_parent="wing_L_inner",
                        target_child="wing_L_tip",
                    )
                ],
            ),
            ChainMapping(
                role="right_wing",
                anchor_type="reference_pose",
                anchor_joint="wing_R_inner",
                parts=[
                    PartEdgeMapping(
                        source_part="right_outer",
                        target_parent="wing_R_inner",
                        target_child="wing_R_tip",
                    )
                ],
            ),
        ],
        root_policy="reference_pose",
        unobserved_limb_policy="reference_pose",
    )
    return skel, proxy, mapping
