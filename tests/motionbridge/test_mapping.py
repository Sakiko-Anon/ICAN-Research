"""Unit tests for configured mapping validation and zero-hardcoded-index invariance."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.mapping.configured import ConfiguredMapper
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.schema.mapping import ChainMapping, MappingSpec, PartEdgeMapping
from motionbridge.schema.observation import MotionObservation, Provenance
from motionbridge.schema.rig import SkeletonSpec
from motionbridge.schema.validation import ValidationError


def _permute_and_rename_skeleton(skel: SkeletonSpec, perm: np.ndarray, prefix: str = "ren_") -> SkeletonSpec:
    """Apply an invertible permutation + renaming to a SkeletonSpec."""
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(len(perm))

    new_ids = [f"{prefix}{skel.joint_ids[i]}" for i in perm]
    new_names = [f"{prefix}{skel.joint_names[i]}" for i in perm]
    new_parents = np.array(
        [-1 if int(skel.parents[i]) < 0 else int(inv_perm[int(skel.parents[i])]) for i in perm],
        dtype=np.int32,
    )
    new_root = int(inv_perm[skel.root_idx])
    return SkeletonSpec(
        skeleton_id=f"{skel.skeleton_id}_permuted",
        joint_ids=new_ids,
        joint_names=new_names,
        parents=new_parents,
        rest_offsets=skel.rest_offsets[perm].copy(),
        rest_local_rotations=skel.rest_local_rotations[perm].copy(),
        rest_global_positions=skel.rest_global_positions[perm].copy(),
        root_idx=new_root,
        frame_spec=skel.frame_spec,
    )


def _rename_mapping(mapping: MappingSpec, target_skeleton_id: str, prefix: str = "ren_") -> MappingSpec:
    d = copy.deepcopy(mapping.to_json_dict())
    d["mapping_id"] = f"{mapping.mapping_id}_permuted"
    d["target_skeleton"] = target_skeleton_id
    for ch in d["chains"]:
        if ch["anchor"]["joint"] is not None:
            ch["anchor"]["joint"] = f"{prefix}{ch['anchor']['joint']}"
        for p in ch["parts"]:
            p["target_edge"] = [f"{prefix}{p['target_edge'][0]}", f"{prefix}{p['target_edge'][1]}"]
    for preset in (d.get("reference_pose_config", {}).get("presets") or {}).values():
        for ed in preset.get("edge_directions", []):
            ed["parent"] = f"{prefix}{ed['parent']}"
            ed["child"] = f"{prefix}{ed['child']}"
    return MappingSpec.from_json_dict(d)


def test_no_hardcoded_indices_permutation_and_renaming_invariance(
    xbot_skeleton, simple_test_proxy, simple_test_mapping
):
    """Permuting all 52 joints into a non-BFS random order and renaming every joint ID must produce
    IDENTICAL FK positions (aligned by joint ID) within 1e-12 BU!"""
    rng = np.random.default_rng(2026)
    perm = rng.permutation(xbot_skeleton.num_joints)
    skel_perm = _permute_and_rename_skeleton(xbot_skeleton, perm)
    assert not skel_perm.is_bfs_ordered()  # Verify genuinely non-BFS!
    map_perm = _rename_mapping(simple_test_mapping, skel_perm.skeleton_id)

    # Create synthetic arm+leg motion observation
    T = 10
    ts = np.arange(T, dtype=np.float64) / 10.0
    ang = np.linspace(0.0, np.pi / 2, T)
    dirs = np.zeros((T, 4, 3), dtype=np.float64)
    dirs[:, 0] = np.stack([np.sin(ang), -np.cos(ang), np.zeros(T)], axis=-1)
    dirs[:, 1] = np.stack([np.sin(ang + 0.4), -np.cos(ang + 0.4), 0.2 * np.sin(ang)], axis=-1)
    dirs[:, 2] = np.stack([np.zeros(T), -np.cos(0.5 * ang), np.sin(0.5 * ang)], axis=-1)
    dirs[:, 3] = np.stack([np.zeros(T), -np.cos(0.2 * ang), -np.sin(0.2 * ang)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    obs = MotionObservation(
        timestamps=ts,
        source_frame_ids=np.arange(T, dtype=np.int64) * 3,
        part_ids=["left_upper_arm", "left_forearm", "right_thigh", "right_shin"],
        part_directions=dirs,
        direction_valid=np.ones((T, 4), dtype=bool),
        provenance_part=np.full((T, 4), Provenance.OBSERVED),
    )

    pol = {"mode": "dense", "target_fps": 30.0, "reference_pose": "standing"}
    cond_orig = build_motion_condition(obs, simple_test_proxy, xbot_skeleton, simple_test_mapping, pol)
    cond_perm = build_motion_condition(obs, simple_test_proxy, skel_perm, map_perm, pol)

    res_orig = DeterministicBackend().generate(cond_orig, build_initial_pose(cond_orig, method="pchip"))
    res_perm = DeterministicBackend().generate(cond_perm, build_initial_pose(cond_perm, method="pchip"))

    # Align permuted result back by joint ID!
    for orig_j, jid in enumerate(xbot_skeleton.joint_ids):
        perm_j = skel_perm.joint_index(f"ren_{jid}")
        max_diff = float(np.max(np.abs(res_orig.global_positions_fk[:, orig_j] - res_perm.global_positions_fk[:, perm_j])))
        assert max_diff < 1e-12, f"Mismatch on joint {jid}: {max_diff}"


def test_mapping_error_diagnostics(xbot_skeleton, simple_test_proxy):
    mapper = ConfiguredMapper()

    # 1. Non-existent joint
    m_missing = MappingSpec(
        mapping_id="bad_missing",
        source_proxy=simple_test_proxy.proxy_id,
        target_skeleton=xbot_skeleton.skeleton_id,
        chains=[
            ChainMapping(
                role="left_arm",
                parts=[PartEdgeMapping("left_upper_arm", "mixamorig:LeftArm", "mixamorig:NO_SUCH_JOINT")],
            )
        ],
    )
    with pytest.raises(ValidationError) as e1:
        mapper.resolve(simple_test_proxy, xbot_skeleton, m_missing)
    assert e1.value.code == "MISSING_JOINT"

    # 2. Reversed edge (child -> parent)
    m_rev = MappingSpec(
        mapping_id="bad_rev",
        source_proxy=simple_test_proxy.proxy_id,
        target_skeleton=xbot_skeleton.skeleton_id,
        chains=[
            ChainMapping(
                role="left_arm",
                parts=[PartEdgeMapping("left_upper_arm", "mixamorig:LeftForeArm", "mixamorig:LeftArm")],
            )
        ],
    )
    with pytest.raises(ValidationError) as e2:
        mapper.resolve(simple_test_proxy, xbot_skeleton, m_rev)
    assert e2.value.code == "REVERSED_EDGE"

    # 3. Duplicate/conflicting target edge
    m_dup = MappingSpec(
        mapping_id="bad_dup",
        source_proxy=simple_test_proxy.proxy_id,
        target_skeleton=xbot_skeleton.skeleton_id,
        chains=[
            ChainMapping(
                role="left_arm",
                parts=[
                    PartEdgeMapping("left_upper_arm", "mixamorig:LeftArm", "mixamorig:LeftForeArm"),
                    PartEdgeMapping("left_forearm", "mixamorig:LeftArm", "mixamorig:LeftForeArm"),
                ],
            )
        ],
    )
    with pytest.raises(ValidationError) as e3:
        mapper.resolve(simple_test_proxy, xbot_skeleton, m_dup)
    assert e3.value.code == "CONFLICTING_EDGE"

    # 4. Unsupported multi-hop chain (LeftArm -> LeftHand skips LeftForeArm)
    m_multihop = MappingSpec(
        mapping_id="bad_multihop",
        source_proxy=simple_test_proxy.proxy_id,
        target_skeleton=xbot_skeleton.skeleton_id,
        chains=[
            ChainMapping(
                role="left_arm",
                parts=[PartEdgeMapping("left_upper_arm", "mixamorig:LeftArm", "mixamorig:LeftHand")],
            )
        ],
    )
    with pytest.raises(ValidationError) as e4:
        mapper.resolve(simple_test_proxy, xbot_skeleton, m_multihop)
    assert e4.value.code == "UNSUPPORTED_MULTI_HOP_CHAIN"
