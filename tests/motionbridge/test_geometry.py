"""Unit tests for coordinates, rotations (including near-180 deg & swing-twist), and timebase."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from motionbridge.geometry.coordinates import (
    CANONICAL_FRAME,
    frame_basis_transform,
    transform_points,
    transform_vectors,
)
from motionbridge.geometry.rotations import (
    align_vectors,
    mat_geodesic_deg,
    mat_to_quat,
    mat_to_rot6d_cols,
    quat_geodesic_deg,
    quat_to_mat,
    rot6d_cols_to_mat,
    swing_twist_decompose,
    unit,
)
from motionbridge.geometry.timebase import build_target_timeline, resample_directions
from motionbridge.schema.observation import Provenance
from motionbridge.schema.rig import FrameSpec


def test_align_vectors_general_and_near_180():
    rng = np.random.default_rng(123)
    for _ in range(50):
        a = unit(rng.normal(size=3))
        b = unit(rng.normal(size=3))
        R = align_vectors(a, b)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
        assert np.allclose(R @ a, b, atol=1e-10)

    # Exact antiparallel & near-180 deg cases
    for a in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), unit(np.array([1.0, -2.0, 3.0]))):
        for eps in (0.0, 1e-12, 1e-8, 1e-5):
            b = unit(-a + eps * np.array([0.3, -0.7, 0.5]))
            R = align_vectors(a, b)
            assert np.all(np.isfinite(R))
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
            assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)
            assert np.allclose(R @ a, b, atol=1e-9)


def test_quat_and_rot6d_roundtrip():
    rng = np.random.default_rng(7)
    R = Rotation.random(20, random_state=rng).as_matrix()
    q = mat_to_quat(R)
    R2 = quat_to_mat(q)
    assert float(np.max(mat_geodesic_deg(R, R2))) < 1e-11
    assert float(np.max(quat_geodesic_deg(q, -q))) < 1e-11

    r6 = mat_to_rot6d_cols(R)
    R3 = rot6d_cols_to_mat(r6)
    assert float(np.max(mat_geodesic_deg(R, R3))) < 1e-11


def test_swing_twist_axial_unidentifiability():
    """Two rotations mapping the same bone vector to the same target direction with different axial twist
    have 0 deg swing error but non-zero twist error."""
    bone_axis = np.array([1.0, 0.0, 0.0])
    target_dir = unit(np.array([0.5, 0.7, -0.5]))
    R_swing = align_vectors(bone_axis, target_dir)
    R_twist_60 = Rotation.from_rotvec(np.radians(60.0) * bone_axis).as_matrix()
    R_with_twist = R_swing @ R_twist_60

    # Both map bone_axis to the exact same target_dir!
    assert np.allclose(R_swing @ bone_axis, target_dir, atol=1e-12)
    assert np.allclose(R_with_twist @ bone_axis, target_dir, atol=1e-12)

    # Relative rotation R_swing.T @ R_with_twist is pure 60 deg axial twist!
    sw_deg, tw_deg, _, _ = swing_twist_decompose(R_swing.T @ R_with_twist, bone_axis)
    assert sw_deg < 1e-9
    assert abs(tw_deg - 60.0) < 1e-9


def test_coordinate_frame_transform_blender_zup():
    blender_frame = FrameSpec(handedness="right", up="+Z", forward="-Y", length_unit="m", scale=1.0)
    T = frame_basis_transform(CANONICAL_FRAME, blender_frame)
    assert np.allclose(T @ T.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(T), 1.0, atol=1e-12)
    # Canonical +Y (up) -> Blender +Z (up); canonical +Z (forward) -> Blender -Y (forward)
    assert np.allclose(transform_vectors(np.array([0.0, 1.0, 0.0]), CANONICAL_FRAME, blender_frame), [0.0, 0.0, 1.0])
    assert np.allclose(transform_vectors(np.array([0.0, 0.0, 1.0]), CANONICAL_FRAME, blender_frame), [0.0, -1.0, 0.0])

    # Refuses uncalibrated Pi3 -> metric BU conversion without explicit opt-in
    pi3_frame = FrameSpec(length_unit="uncalibrated_pi3")
    try:
        transform_points(np.array([[1.0, 2.0, 3.0]]), pi3_frame, CANONICAL_FRAME)
        raise AssertionError("Expected ValueError for uncalibrated unit conversion")
    except ValueError:
        pass


def test_timebase_exact_timestamps_and_occlusion_boundary():
    # Downsampled 6 FPS capture of a 30 FPS video (stride 5: S = 0, 5, 10, 15, 20)
    src_ids = np.array([0, 5, 10, 15, 20], dtype=np.int64)
    src_t = src_ids.astype(np.float64) / 30.0
    dst_t, dst_ids = build_target_timeline(src_t, src_ids, target_fps=30.0, num_frames=21)
    assert len(dst_t) == 21
    assert np.allclose(dst_t[-1] - dst_t[0], 20.0 / 30.0, atol=1e-12)
    assert dst_ids[0] == 0 and dst_ids[5] == 5 and dst_ids[20] == 20

    # Mark sample index 2 (S=10) as occluded -> frames 6..14 must NOT be marked valid/RESAMPLED!
    dirs = np.zeros((5, 1, 3), dtype=np.float64)
    for i, ang in enumerate(np.linspace(0.0, np.pi / 2, 5)):
        dirs[i, 0] = [np.sin(ang), -np.cos(ang), 0.0]
    valid = np.array([[True], [True], [False], [True], [True]])
    out_d, out_v, out_p = resample_directions(src_t, dirs, valid, dst_t)

    assert out_p[0, 0] == Provenance.OBSERVED and out_v[0, 0]
    assert out_p[2, 0] == Provenance.RESAMPLED and out_v[2, 0]
    assert out_p[5, 0] == Provenance.OBSERVED and out_v[5, 0]
    # Across occluded S=10: frames 6..14 are invalid!
    assert not np.any(out_v[6:15, 0])
    assert out_p[10, 0] == Provenance.OCCLUDED_INTERP
    assert out_p[15, 0] == Provenance.OBSERVED and out_v[15, 0]
    assert out_p[17, 0] == Provenance.RESAMPLED and out_v[17, 0]
