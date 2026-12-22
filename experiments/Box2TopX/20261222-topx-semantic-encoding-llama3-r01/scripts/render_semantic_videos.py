#!/usr/bin/env python3
"""Render synchronized X-Bot comparison videos & contact sheets for 20261222-topx-semantic-encoding-llama3-r01.
Reuses raster.so LBS renderer from prior experiment (run in `s1bbox` conda env with cv2).
Also renders simple skeleton wireframes for non-humanoid Sheep & Bird!
"""
from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
PREV_SCRIPTS = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
UNI_SCRIPTS = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts"
sys.path.insert(0, str(PREV_SCRIPTS))
sys.path.insert(0, str(UNI_SCRIPTS))

import render_box2topx_videos as rv  # noqa: E402
from common_refinement import make_gap_observed_indices, make_keyframe_indices  # noqa: E402

VID_DIR = EXP / "comparisons/videos"
SHEET_DIR = EXP / "comparisons/contact_sheets"
VID_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR.mkdir(parents=True, exist_ok=True)
rv.VID_DIR = VID_DIR
rv.SHEET_DIR = SHEET_DIR


def render_skeleton_strip(title, items, parents, out_name, w=300, h=300):
    """Render side-by-side 3D wireframe strips for non-humanoid rigs (Sheep/Bird)."""
    T = min(len(x[1]) for x in items)
    W = w * len(items)
    H = h + 28
    out_mp4 = VID_DIR / f"{out_name}.mp4"
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    idxs = np.linspace(0, T - 1, min(6, T)).round().astype(int).tolist()
    sheet_rows = []
    # Root-centered scale so limbs remain clearly visible even when raw Llama-3 root drifts wildly!
    centered = [x[1] - x[1][:, 0:1, :] for x in items]
    all_c = np.concatenate(centered, axis=0)
    span = max(float(all_c.ptp(axis=(0, 1)).max()), 1e-3)
    ang = np.deg2rad(35.0)
    ca, sa = np.cos(ang), np.sin(ang)

    for t in range(T):
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        for i, (lbl, pos) in enumerate(items):
            ox = i * w
            cv2.rectangle(canvas, (ox, 0), (ox + w, 28), (38, 46, 62), -1)
            cv2.putText(canvas, lbl, (ox + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            pts = centered[i][t]
            px = pts[:, 0] * ca + pts[:, 2] * sa
            py = pts[:, 1]
            scale = (min(w, h) * 0.72) / span
            u = (px * scale + ox + w * 0.5).astype(int)
            v = (28 + h * 0.55 - py * scale).astype(int)
            for j, p in enumerate(parents):
                if p >= 0:
                    cv2.line(canvas, (u[p], v[p]), (u[j], v[j]), (50, 95, 175), 2, cv2.LINE_AA)
            for j in range(len(parents)):
                col = (210, 60, 40) if j == 0 else (30, 50, 80)
                cv2.circle(canvas, (u[j], v[j]), 3, col, -1, cv2.LINE_AA)
            cv2.line(canvas, (ox, 0), (ox, H), (210, 210, 210), 1)
        cv2.putText(canvas, f"{title} f={t:03d}/{T-1:03d}", (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
        vw.write(canvas)
        if t in idxs:
            sheet_rows.append(canvas)
    vw.release()
    cv2.imwrite(str(SHEET_DIR / f"{out_name}_sheet.jpg"), np.vstack(sheet_rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[Video] {out_mp4.name} ({out_mp4.stat().st_size // 1024} KB)")


def main():
    lbs = rv.load_lbs_cache()

    # 1) 4-Group Semantic Ablation strip (left arm raise, cfg=2 for B/D, cfg=1 for A/C)
    abl_dir = EXP / "runs/semantic_ablation"
    paths = [
        ("A cached+zero", abl_dir / "xbot_left_arm_raise_obj_A_cached_zero_cfg1_s42.npz"),
        ("B cached+Llama-3", abl_dir / "xbot_left_arm_raise_obj_B_cached_text_cfg2_s42.npz"),
        ("C native+zero", abl_dir / "xbot_left_arm_raise_obj_C_native_zero_cfg1_s42.npz"),
        ("D native+Llama-3", abl_dir / "xbot_left_arm_raise_obj_D_native_text_cfg2_s42.npz"),
    ]
    if all(p.exists() for _, p in paths):
        loaded = [(lbl, np.load(p)) for lbl, p in paths]
        parents = loaded[0][1]["parents"].astype(np.int32)
        ref_pos = loaded[0][1]["global_positions"][:60]
        items = [(lbl, z["global_positions"][:60], z["local_rotations"][:60]) for lbl, z in loaded]
        rv.render_strip("Ablation LeftArmRaise", items, parents, set(), ref_pos, "ablation_abcd_left_arm_raise", lbs, w=260, h=300)

    # 2) Box2TopX semantic retest comparison strips
    ret_dir = EXP / "runs/box2topx_semantic_retest"
    for cname, cond, obs in [
        ("standing-lifting_arm", "K3_9", make_keyframe_indices(9, 60)),
        ("N07_run", "K3_9", make_keyframe_indices(9, 60)),
        ("N12_punch_kick", "G3_30", make_gap_observed_indices(30, 60)[0]),
    ]:
        t3n = ret_dir / f"{cname}_{cond}_T3_no_sem_s42.npz"
        t3f = ret_dir / f"{cname}_{cond}_T3_full_sem_s42.npz"
        t4n = ret_dir / f"{cname}_{cond}_T4_R5_no_sem_s42.npz"
        t4f = ret_dir / f"{cname}_{cond}_T4_R5_full_sem_s42.npz"
        if not all(p.exists() for p in (t3n, t3f, t4n, t4f)):
            continue
        ref_p, ref_q, parents, _, ref_lbl = rv.load_ref(cname)
        z3n, z3f, z4n, z4f = np.load(t3n), np.load(t3f), np.load(t4n), np.load(t4f)
        items = [
            (ref_lbl, ref_p, ref_q),
            ("T3 no_sem", z3n["global_positions"][:60], z3n["local_rotations"][:60]),
            ("T3 full_sem", z3f["global_positions"][:60], z3f["local_rotations"][:60]),
            ("T4+R5 no_sem", z4n["global_positions"][:60], z4n["local_rotations"][:60]),
            ("T4+R5 full_sem", z4f["global_positions"][:60], z4f["local_rotations"][:60]),
        ]
        rv.render_strip(f"{cname} [{cond}]", items, parents, set(obs), ref_p, f"retest_{cname}_{cond}_sem", lbs, w=230, h=280)

    # 3) Non-humanoid strips (Sheep & Bird)
    for label, pkeys in [
        ("sheep", ["sheep_walk", "sheep_jump", "sheep_lower_head"]),
        ("bird", ["bird_walk", "bird_jump", "bird_flap"]),
    ]:
        nh_dir = EXP / "runs/nonhumanoid" / label
        files = [nh_dir / f"{k}_s42.npz" for k in pkeys]
        if all(f.exists() for f in files):
            loaded = [np.load(f) for f in files]
            parents = loaded[0]["parents"].astype(np.int32)
            items = [(k.replace(f"{label}_", ""), z["positions_fk"]) for k, z in zip(pkeys, loaded)]
            render_skeleton_strip(f"{label.upper()} (Llama-3-8B)", items, parents, f"nonhumanoid_{label}_llama3")


if __name__ == "__main__":
    main()
