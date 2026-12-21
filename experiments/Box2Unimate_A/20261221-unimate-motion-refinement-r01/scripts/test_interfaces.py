#!/usr/bin/env python3
"""Unit tests for 20261221-unimate-motion-refinement-r01 (Section 3 requirements).

Tests:
1. Root channel definitions (Y height [1], XZ vel [0,2], ignored facing_quat [3:9], local_vel [9:12]).
2. Multi-child HML rotation replica consistency (Hips->[1,2,3], Spine2->[10,11,12], LeftHand->[22..26], RightHand->[27..31]).
3. 61 input poses -> 60 feature frames -> 60 decoded poses correspondence.
4. A5 Dense exact locked channel audit.
5. Encode -> normalize -> denormalize -> decode -> FK round-trip (< 1e-4 BU, < 0.1 deg).
6. ZERO DATA LEAKAGE test: corrupting hidden frames with random garbage produces
   BIT-IDENTICAL interpolated init, masked `x1_known`, and `keep_mask`.
7. Raw vs R5 kinematic correction separation (R5 never mutates raw arrays, preserves obs frames exactly, zero bone stretch).
"""
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
PREV = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01")
UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
RIG_COND = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy")

sys.path.insert(0, str(EXP / "scripts"))
sys.path.insert(0, str(UNI))

from common_refinement import (
    build_hml_full_pose_mask,
    build_hml_limb_gap_mask,
    child_slots_of,
    encode_poses_to_unimate,
    fk_52,
    interp_pose_sequence,
    kinematic_correct_r5,
    make_gap_observed_indices,
    make_keyframe_indices,
    rot_angle_deg,
)
from Animation import Animation, positions_global
from Quaternions import Quaternions
from data_process.utils.skeleton import get_root_facing_quat
from unimate.dataset.transforms import apply_normalization
from unimate.utils.motion_utils import (
    compute_rots_from_tpos,
    compute_unimate_motion_feats,
    recover_unimate_anim_from_rot,
    recover_unimate_joint_pos_from_rot,
)


def main():
    rig = np.load(RIG_COND, allow_pickle=True).item()["XBot52"]
    names = list(rig["joint_names"])
    parents = np.asarray(rig["parents"], dtype=np.int32)
    offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    bone_lens = np.linalg.norm(offsets[1:], axis=-1)[None, :]
    face = [names.index("mixamorig:RightUpLeg"), names.index("mixamorig:LeftUpLeg")]
    stats = np.load(UNI / "outputs/unimate_uniml3d_f60_v3/dataset_stats.npy", allow_pickle=True).item()["mixamo"]
    mean = np.tile(stats["mean_local"], (52, 1)).astype(np.float64)
    mean[0] = stats["mean_root"]
    std = np.tile(stats["std_local"], (52, 1)).astype(np.float64)
    std[0] = stats["std_root"]

    # Load S08_root_translate_yaw (tests both root translation & yaw!)
    z0 = np.load(PREV / "features/encoded/S08_root_translate_yaw.npz")
    # Reconstruct 61 poses from saved gt60 by repeating last pose for frame 60 (purely for unit test)
    gt60_pos = z0["gt_global_positions"].astype(np.float64)
    gt60_lrot = z0["gt_local_rotations"].astype(np.float64)
    lrot61 = np.concatenate([gt60_lrot, gt60_lrot[-1:]], axis=0)
    root61 = np.concatenate([gt60_pos[:, 0], gt60_pos[-1:, 0]], axis=0)

    # Test 1 & 3: 61 poses -> 60 feature frames, root channel definitions
    feats, norm, gpos61 = encode_poses_to_unimate(
        lrot61, root61, parents, offsets, mean, std,
        Animation, Quaternions, positions_global,
        get_root_facing_quat, compute_rots_from_tpos,
        compute_unimate_motion_feats, apply_normalization, face,
    )
    assert feats.shape == (60, 52, 12), feats.shape
    # Root [1] equals Hips Y height!
    y_diff = float(np.max(np.abs(feats[:, 0, 1] - gpos61[:60, 0, 1])))
    assert y_diff < 1e-10, f"Root Y mismatch: {y_diff}"
    # Root [0,2] is ALWAYS 0 in compute_rifke (positions[:,0:1,[0,2]] subtracted from all joints including root!)
    assert float(np.max(np.abs(feats[:, 0, [0, 2]]))) < 1e-10, "compute_rifke root XZ should always be 0"
    # Actual root XZ linear velocity lives in features[:, 0, [9, 11]] (compute_local_velocity)!
    assert float(np.max(np.abs(feats[59, 0, [9, 11]]))) < 1e-10, "Last static frame root vel [9,11] != 0"
    assert float(np.max(np.abs(feats[:59, 0, [9, 11]]))) > 1e-4, "S08 should have nonzero root XZ vel in [9,11]"
    print(f"[PASS] Test 1/3: 61->60 framing & root channels verified (Y_err={y_diff:.2e}, root[0,2]==0, root[9,11]=XZ vel)")

    # Test 2: Multi-child HML rotation replicas
    hips_slots = child_slots_of([0], parents)
    spine2_slots = child_slots_of([names.index("mixamorig:Spine2")], parents)
    lhand_slots = child_slots_of([names.index("mixamorig:LeftHand")], parents)
    rhand_slots = child_slots_of([names.index("mixamorig:RightHand")], parents)
    assert hips_slots == [1, 2, 3], hips_slots
    assert spine2_slots == [10, 11, 12], spine2_slots
    assert len(lhand_slots) == 5 and len(rhand_slots) == 5
    for slots in (hips_slots, spine2_slots, lhand_slots, rhand_slots):
        ref_r = feats[:, slots[0], 3:9]
        for s in slots[1:]:
            assert float(np.max(np.abs(feats[:, s, 3:9] - ref_r))) < 1e-12
    print(f"[PASS] Test 2: Multi-child HML replicas identical (Hips={hips_slots}, Spine2={spine2_slots})")

    # Test 4: A5 Dense mask exact coverage
    m_dense = build_hml_full_pose_mask((71, 12, 60), list(range(60)), n_valid=60)
    assert m_dense[:52, :9, :60].all()
    assert not m_dense[52:].any()
    assert not m_dense[:52, 9:12, :60].any()  # vel free (never leaks t+1!)
    # Root [0,2] is always 0.0 in compute_rifke (no leakage), so check masked x1_known invariance in Test 6!
    # Single-limb gap mask keeps Spine2 replicas locked when LeftArm is missing
    larm = [names.index(f"mixamorig:{n}") for n in ("LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand")]
    m_limb = build_hml_limb_gap_mask((71, 12, 60), 20, 40, larm, parents, n_valid=60)
    for s in spine2_slots:
        assert m_limb[s, 3:9, :].all(), f"Spine2 replica {s} unlocked!"
    assert not m_limb[names.index("mixamorig:LeftArm"), 3:9, 20:40].any()
    print("[PASS] Test 4: A5 Dense & limb-gap HML masks verified (Spine2 replicas preserved)")

    # Test 5: Round-trip accuracy (< 1e-4 BU, < 0.1 deg)
    denorm = norm * std[None] + mean[None]
    fk_id = recover_unimate_joint_pos_from_rot(denorm, parents, offsets)
    rec_anim = recover_unimate_anim_from_rot(denorm, parents, offsets)
    has_child = np.isin(np.arange(52), parents[1:])
    fk_rms = float(np.sqrt(np.mean(np.sum((fk_id - gpos61[:60]) ** 2, axis=-1))))
    rot_max = float(rot_angle_deg(rec_anim.rotations.qs, lrot61[:60])[:, has_child].max())
    assert fk_rms < 1e-4 and rot_max < 0.1
    print(f"[PASS] Test 5: Round-trip fk_rms={fk_rms:.2e} BU, rot_max={rot_max:.4f} deg")

    # Test 6: ZERO DATA LEAKAGE test (corrupt hidden frames with random garbage!)
    rng = np.random.default_rng(123)
    kf_idx = make_keyframe_indices(9, 60)
    corrupt_q = lrot61.copy()
    corrupt_r = root61.copy()
    hidden = [t for t in range(61) if t not in set(kf_idx)]
    rand_q = rng.normal(size=(len(hidden), 52, 4))
    rand_q /= np.linalg.norm(rand_q, axis=-1, keepdims=True)
    corrupt_q[hidden] = rand_q
    corrupt_r[hidden] = rng.uniform(-10.0, 10.0, size=(len(hidden), 3))

    for method in ("slerp", "pchip"):
        p_a, q_a = interp_pose_sequence(lrot61, root61, kf_idx, method, offsets, parents)
        p_b, q_b = interp_pose_sequence(corrupt_q, corrupt_r, kf_idx, method, offsets, parents)
        assert float(np.max(np.abs(p_a - p_b))) < 1e-12, f"LEAKAGE in {method} positions!"
        assert float(np.max(np.abs(q_a - q_b))) < 1e-12, f"LEAKAGE in {method} rotations!"

    # Also check masked `x1_known` invariance when encoded from clean vs corrupted!
    _, n_clean, _ = encode_poses_to_unimate(
        lrot61, root61, parents, offsets, mean, std,
        Animation, Quaternions, positions_global,
        get_root_facing_quat, compute_rots_from_tpos,
        compute_unimate_motion_feats, apply_normalization, face,
    )
    _, n_corrupt, _ = encode_poses_to_unimate(
        corrupt_q, corrupt_r, parents, offsets, mean, std,
        Animation, Quaternions, positions_global,
        get_root_facing_quat, compute_rots_from_tpos,
        compute_unimate_motion_feats, apply_normalization, face,
    )
    m_sp = build_hml_full_pose_mask((71, 12, 60), kf_idx, n_valid=60)[:52]
    m_tjf = m_sp.transpose(2, 0, 1)  # (60, 52, 12)
    leak_diff = float(np.max(np.abs(n_clean[m_tjf] - n_corrupt[m_tjf])))
    assert leak_diff < 1e-6, f"LEAKAGE in masked x1_known: {leak_diff}"
    print(f"[PASS] Test 6: ZERO DATA LEAKAGE verified (SLERP/PCHIP diff=0, masked x1_known diff={leak_diff:.2e})")

    # Test 7: R5 non-mutating, exact obs preservation, zero bone stretch
    raw_q = corrupt_q[:60].copy()
    raw_r = corrupt_r[:60].copy()
    raw_q_snap = raw_q.copy()
    init_p, init_q = interp_pose_sequence(lrot61[:60], root61[:60], kf_idx, "pchip", offsets, parents)
    r5_p, r5_q = kinematic_correct_r5(raw_q, raw_r, init_q, init_p[:, 0], kf_idx, offsets, parents)
    assert np.array_equal(raw_q, raw_q_snap), "R5 mutated raw input!"
    assert float(np.max(np.abs(r5_p[kf_idx] - init_p[kf_idx]))) < 1e-12, "R5 broke observed frame!"
    blen_err = float(np.max(np.abs(np.linalg.norm(r5_p[:, 1:] - r5_p[:, parents[1:]], axis=-1) - bone_lens)))
    assert blen_err < 1e-12, f"Bone stretch: {blen_err}"
    print(f"[PASS] Test 7: R5 non-mutating, obs exact, max bone stretch={blen_err:.2e} BU")

    out = {"status": "ALL_7_TESTS_PASSED", "roundtrip_fk_rms": fk_rms, "roundtrip_rot_max_deg": rot_max, "leak_diff": leak_diff, "r5_bone_err": blen_err}
    (EXP / "metrics/unit_tests.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== ALL 7 INTERFACE & ZERO-LEAKAGE UNIT TESTS PASSED ===")


if __name__ == "__main__":
    main()
