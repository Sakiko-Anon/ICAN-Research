"""Stage 3 non-model verification: S01-S08 KTJD-17 round-trip, mapping, root, and zero-leakage tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
SCRIPT_DIR = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from box2topx_adapter import (  # noqa: E402
    build_condition_mask,
    build_zero_leakage_interp,
    decode_motion,
    encode_motion,
    fk_xbot,
    load_xbot52_rig,
    mat_geodesic_deg,
    quat_geodesic_deg,
    wxyz_to_mat,
)

OUT_DIR = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"
SYN_DIR = ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded"


def main():
    rig, joint_sem, zero_text = load_xbot52_rig()
    results = []
    all_pass = True

    print("=== Stage 3a: S01-S08 KTJD-17 Encode-Decode Round-Trip (no model) ===")
    for p in sorted(SYN_DIR.glob("S*.npz")):
        z = np.load(p, allow_pickle=True)
        gt_pos = z["gt_global_positions"].astype(np.float64)
        gt_quat = z["gt_local_rotations"].astype(np.float64)
        # Verify quaternion wxyz convention on S01
        if p.name.startswith("S01"):
            assert np.allclose(np.abs(gt_quat[0, :, 0]), 1.0, atol=1e-4), "Expected wxyz identity on S01!"
        # Verify X-Bot FK matches gt_pos before encoding
        fk_check = fk_xbot(gt_pos[:, 0], gt_quat, rig)
        fk_in_err = float(np.sqrt(np.mean((fk_check - gt_pos) ** 2)))

        enc = encode_motion(gt_pos[:, 0], gt_quat, rig)
        dec = decode_motion(enc["norm"], rig, origin_xz=enc["origin_xz"], ground_shift_y=enc["ground_shift_y"], strict_gt=False)

        pos_fk_rms = float(np.sqrt(np.mean((dec["positions_fk"] - gt_pos) ** 2)))
        pos_direct_rms = float(np.sqrt(np.mean((dec["positions_direct"] - gt_pos) ** 2)))
        dir_fk_gap = float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])))
        rot_err_max = float(np.max(quat_geodesic_deg(dec["local_quat_wxyz"], gt_quat)))
        root_pos_err = float(np.max(np.abs(dec["positions_fk"][:, 0] - gt_pos[:, 0])))
        root_rot_err = float(np.max(quat_geodesic_deg(dec["local_quat_wxyz"][:, 0], gt_quat[:, 0])))
        # Bone length stability
        parents = rig["parents"]
        bl_gt = np.linalg.norm(gt_pos[:, 1:] - gt_pos[:, parents[1:]], axis=-1)
        bl_dec = np.linalg.norm(dec["positions_fk"][:, 1:] - dec["positions_fk"][:, parents[1:]], axis=-1)
        bl_err_max = float(np.max(np.abs(bl_dec - bl_gt)))
        # Heading check on S08
        hd_ok = bool(np.all(enc["heading_valid"]))
        passed = (pos_fk_rms < 1e-4) and (rot_err_max < 0.1) and (dir_fk_gap < 1e-4) and (bl_err_max < 1e-4)
        all_pass = all_pass and passed

        row = {
            "clip": p.stem,
            "frames": int(gt_pos.shape[0]),
            "fk_input_rms": fk_in_err,
            "pos_fk_rms_BU": pos_fk_rms,
            "pos_direct_rms_BU": pos_direct_rms,
            "direct_minus_fk_max_BU": dir_fk_gap,
            "rot_err_max_deg": rot_err_max,
            "root_pos_max_err_BU": root_pos_err,
            "root_rot_max_err_deg": root_rot_err,
            "bone_len_max_err_BU": bl_err_max,
            "heading_all_valid": hd_ok,
            "degenerate_6d": int(dec["degenerate_6d"].sum()),
            "pass": passed,
        }
        results.append(row)
        print(f"  {p.stem:30s} fk_rms={pos_fk_rms:.2e} dir-fk={dir_fk_gap:.2e} rot_max={rot_err_max:.4f}° root_err={root_pos_err:.2e} bl_err={bl_err_max:.2e} PASS={passed}")

    # Zero-leakage test: corrupt ALL hidden frames to huge garbage (NaN/999) and verify identical init + condition!
    print("\n=== Stage 3b: Zero-Leakage Unit Test ===")
    z8 = np.load(SYN_DIR / "S08_root_translate_yaw.npz", allow_pickle=True)
    gt_p8 = z8["gt_global_positions"].astype(np.float64)
    gt_q8 = z8["gt_local_rotations"].astype(np.float64)
    T, J = gt_p8.shape[:2]
    kf = np.array([0, 8, 16, 24, 32, 40, 48, 56, 59])
    obs_mask = np.zeros((T, J), dtype=bool)
    obs_mask[kf, :] = True

    corrupted_root = gt_p8[:, 0].copy()
    corrupted_quat = gt_q8.copy()
    hidden_f = ~obs_mask[:, 0]
    corrupted_root[hidden_f] = 999.0
    corrupted_quat[~obs_mask] = np.array([0.0, 1.0, 0.0, 0.0])

    r_clean, q_clean = build_zero_leakage_interp(gt_p8[:, 0], gt_q8, obs_mask, mode="pchip")
    r_corr, q_corr = build_zero_leakage_interp(corrupted_root, corrupted_quat, obs_mask, mode="pchip")
    leak_diff = max(float(np.max(np.abs(r_clean - r_corr))), float(np.max(np.abs(q_clean - q_corr))))
    # Also check condition mask does NOT lock velocity (9:12) or contact (12) on isolated keyframes!
    cm = build_condition_mask(obs_mask, channels="pos_rot_root", lock_vel_on_contiguous=True)
    vel_locked_on_sparse = bool(cm[kf[:-1], :, 9:13].any())
    # Verify encoding corrupted vs clean init is bit-identical
    e_clean = encode_motion(r_clean, q_clean, rig)
    e_corr = encode_motion(r_corr, q_corr, rig)
    enc_leak_diff = float(np.max(np.abs(e_clean["norm"] - e_corr["norm"])))
    zl_pass = (leak_diff == 0.0) and (enc_leak_diff == 0.0) and (not vel_locked_on_sparse)
    print(f"  interp_leak_diff={leak_diff:.2e}, enc_leak_diff={enc_leak_diff:.2e}, vel_locked_on_sparse={vel_locked_on_sparse}, PASS={zl_pass}")
    all_pass = all_pass and zl_pass

    # Save round-trip report
    out_json = OUT_DIR / "metrics/stage3_roundtrip_and_leakage.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "all_pass": all_pass,
        "roundtrip_S01_S08": results,
        "zero_leakage_test": {
            "interp_leak_diff": leak_diff,
            "enc_leak_diff": enc_leak_diff,
            "vel_locked_on_sparse_kf": vel_locked_on_sparse,
            "pass": zl_pass,
        },
        "thresholds": {"pos_fk_rms_BU": 1e-4, "rot_err_max_deg": 0.1, "direct_minus_fk_max_BU": 1e-4, "bone_len_max_err_BU": 1e-4},
    }, indent=2))
    print(f"\nSaved {out_json} (all_pass={all_pass})")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
