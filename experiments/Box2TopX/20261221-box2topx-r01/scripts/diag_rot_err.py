"""Diagnose per-joint rotation error of T4_TopX_PCHIP_t075 vs B2_PCHIP on held-out D3_test."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"
UNI = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01"
sys.path.insert(0, str(EXP / "scripts"))
sys.path.insert(0, str(UNI / "scripts"))
from box2topx_adapter import load_xbot52_rig, quat_geodesic_deg
from common_refinement import interp_pose_sequence, make_keyframe_indices, make_gap_observed_indices

rig, _, _ = load_xbot52_rig()
names = rig["joint_names"]
parents = rig["parents"]
offsets = rig["tpos_offsets"]
has_child = np.isin(np.arange(52), parents[1:])

# Check held-out K3_9 & G3_30 on N07_run..N12_punch_kick (seed 42 saved .npz)
for cond, obs in [("K3_9", make_keyframe_indices(9, 60)), ("G3_30", make_gap_observed_indices(30, 60)[0])]:
    unk = np.ones(60, dtype=bool)
    unk[obs] = False
    errs_t4 = []
    errs_b2 = []
    for cid in ("N07_run", "N08_walk_turn", "N09_squat_hold", "N10_jump_forward", "N11_wave_left", "N12_punch_kick"):
        zref = np.load(UNI / f"inputs/natural_motion/{cid}.npz")
        rq = zref["local_rotations"][:60].astype(np.float64)
        rp = zref["global_positions"][:60].astype(np.float64)
        _, b2q = interp_pose_sequence(rq, rp[:, 0], obs, "pchip", offsets, parents)
        zt4 = np.load(EXP / f"runs/stage4_60f/test/{cid}_{cond}_T4_pchip_t075_s42.npz")
        t4q = zt4["local_rotations"][:60].astype(np.float64)
        errs_t4.append(quat_geodesic_deg(t4q[unk], rq[unk]).mean(axis=0))
        errs_b2.append(quat_geodesic_deg(b2q[unk], rq[unk]).mean(axis=0))
    mt4 = np.mean(errs_t4, axis=0)
    mb2 = np.mean(errs_b2, axis=0)
    diff = mt4 - mb2
    order = np.argsort(-diff)
    print(f"\n=== {cond} Per-Joint Rot Error (T4_t075 vs B2_PCHIP, mean over N07-N12 s42) ===")
    core = [j for j in range(22) if has_child[j]]
    fingers = [j for j in range(22, 52) if has_child[j]]
    print(f"  Core body (0..21, non-leaf, n={len(core)}):   T4={mt4[core].mean():.2f}°  B2={mb2[core].mean():.2f}°  diff={diff[core].mean():+.2f}°")
    print(f"  Fingers   (22..51, non-leaf, n={len(fingers)}): T4={mt4[fingers].mean():.2f}°  B2={mb2[fingers].mean():.2f}°  diff={diff[fingers].mean():+.2f}°")
    print("  Top 8 joints with largest (T4 - B2) rotation error:")
    for j in order[:8]:
        print(f"    {j:2d} {names[j]:28s}: T4={mt4[j]:5.2f}°  B2={mb2[j]:5.2f}°  diff={diff[j]:+5.2f}°  has_child={bool(has_child[j])}")
