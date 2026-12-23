#!/usr/bin/env python3
"""Render synchronized comparison videos & contact sheets (run in `s1bbox` conda env).
Reuses verified LBS raster.so renderer from 20261221-box2topx-r01.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261222-topx-position-rotation-control-r01"
PREV_SCRIPTS = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
UNI_SCRIPTS = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts"
sys.path.insert(0, str(PREV_SCRIPTS))
sys.path.insert(0, str(UNI_SCRIPTS))

import render_box2topx_videos as rv  # noqa: E402
from common_refinement import make_gap_observed_indices  # noqa: E402

VID_DIR = EXP / "comparisons/videos"
SHEET_DIR = EXP / "comparisons/contact_sheets"
VID_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR.mkdir(parents=True, exist_ok=True)
rv.VID_DIR = VID_DIR
rv.SHEET_DIR = SHEET_DIR


def load_ref(ds_type: str, clip: str):
    z = np.load(EXP / "inputs" / ds_type / f"{clip}.npz")
    return z["global_positions"][:60].astype(np.float64), z["local_rotations"][:60].astype(np.float64), z["parents"].astype(np.int32)


def main():
    lbs = rv.load_lbs_cache()
    ad = EXP / "animations"

    # 1. Synthetic S03_left_arm_raise: Ref vs C1 vs C2(pos) vs C3(rot) vs C5(dir+pos)
    c_sets = [
        ("synthetic", "S03_left_arm_raise", "dense60", "S03_pos_vs_rot"),
        ("synthetic", "S09_forearm_axial_twist", "dense60", "S09_axial_twist_pos_vs_rot"),
        ("d3", "N08_walk_turn", "dense60", "N08_pos_vs_rot"),
        ("d3", "N11_wave_left", "dense60", "N11_pos_vs_rot"),
    ]
    for ds_type, clip, dens, out_name in c_sets:
        ref_p, ref_q, parents = load_ref(ds_type, clip)
        items = [("Ref (GT/D3)", ref_p, ref_q)]
        for cid, lbl in [("C2", "T3 C2 pos-only"), ("C3", "T3 C3 rot-only"), ("C5", "T3 C5 dir+pos")]:
            p = ad / f"{clip}__{dens}__{cid}/T3_TopX_Pure_s42.npz"
            if p.exists():
                z = np.load(p)
                items.append((lbl, z["global_positions"][:60], z["local_rotations"][:60]))
        if len(items) >= 3:
            rv.render_strip(f"{clip} [{dens}]", items, parents, set(range(60)), ref_p, out_name, lbs, w=260, h=300)

    # 2. N08_walk_turn G2_20 (20-frame gap): Ref vs B3_PCHIP vs T3 vs T4 vs T4+R5
    ref_p, ref_q, parents = load_ref("d3", "N08_walk_turn")
    obs20, _, _ = make_gap_observed_indices(20, 60)
    for cid in ("C2", "C5"):
        base = ad / f"N08_walk_turn__G2_20__{cid}"
        items = [("Ref (D3)", ref_p, ref_q)]
        for fn, lbl in [("B3_IK_PCHIP.npz", "B3 IK+PCHIP"), ("T3_TopX_Pure_s42.npz", "T3 Pure"),
                        ("T4_TopX_Guided_s42.npz", "T4 Guided"), ("T4_R5_s42.npz", "T4+R5")]:
            p = base / fn
            if p.exists():
                z = np.load(p)
                items.append((lbl, z["global_positions"][:60], z["local_rotations"][:60]))
        if len(items) >= 3:
            rv.render_strip(f"N08 G2_20 [{cid}]", items, parents, set(obs20), ref_p, f"N08_G2_20_{cid}_methods", lbs, w=230, h=280)

    # 3. DancingBox real Simple_Test strips (R4 IK vs R1 dir vs R2a naive BBox vs R2b derived vs R5 guided)
    for clip in ("standing-lifting_arm", "standing-arm-elbow", "standing-leg-knee", "tpose-arms"):
        d = ad / f"DB__{clip}"
        z_in = np.load(EXP / f"inputs/dancingbox/{clip}.npz")
        m5_p, m5_q = z_in["m5_proxy_pos"][:60], z_in["m5_proxy_quat"][:60]
        parents = z_in["parents"].astype(np.int32)
        items = [("M5 IK (proxy)", m5_p, m5_q)]
        for fn, lbl in [
            ("R1_DB_dir_only_s42.npz", "R1 Dir only"),
            ("R2a_DB_pos_naive_bbox_s42.npz", "R2a Naive BBox"),
            ("R2b_DB_pos_derived_s42.npz", "R2b Derived Pos"),
            ("R3_DB_pos_dir_s42.npz", "R3 Pos+Dir"),
            ("R5_DB_ik_topx_guided_s42.npz", "R5 IK+TopX"),
        ]:
            p = d / fn
            if p.exists():
                z = np.load(p)
                items.append((lbl, z["global_positions"][:60], z["local_rotations"][:60]))
        if len(items) >= 3:
            rv.render_strip(f"DB {clip}", items, parents, set(range(60)), m5_p, f"DB_{clip}_routes", lbs, w=215, h=270)

    print(f"[Render] Done -> {VID_DIR} & {SHEET_DIR}")


if __name__ == "__main__":
    main()
