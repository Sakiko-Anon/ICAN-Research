#!/usr/bin/env python3
"""Export key editable Blender (.blend/.glb/.fbx) animations via verified Blender 4.0.2 exporter."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-position-rotation-control-r01")
EXPORTER = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261221-box2topx-r01/scripts/export_blender_topx.py")
BLENDER = "/home/felix/bin/blender"


def main():
    ad = EXP / "animations"
    candidates = [
        ("S03_C2_T3", ad / "S03_left_arm_raise__dense60__C2/T3_TopX_Pure_s42.npz"),
        ("S03_C3_T3", ad / "S03_left_arm_raise__dense60__C3/T3_TopX_Pure_s42.npz"),
        ("S03_C5_T3", ad / "S03_left_arm_raise__dense60__C5/T3_TopX_Pure_s42.npz"),
        ("S09_ref_axial", EXP / "inputs/synthetic/S09_forearm_axial_twist.npz"),
        ("S09_C2_T3", ad / "S09_forearm_axial_twist__dense60__C2/T3_TopX_Pure_s42.npz"),
        ("S09_C3_T3", ad / "S09_forearm_axial_twist__dense60__C3/T3_TopX_Pure_s42.npz"),
        ("N08_C2_T3", ad / "N08_walk_turn__dense60__C2/T3_TopX_Pure_s42.npz"),
        ("N08_C3root_T3", ad / "N08_walk_turn__dense60__C3_root/T3_TopX_Pure_s42.npz"),
        ("N08_C5_T4", ad / "N08_walk_turn__dense60__C5/T4_TopX_Guided_s42.npz"),
        ("N08_G2_20_C5_T4R5", ad / "N08_walk_turn__G2_20__C5/T4_R5_s42.npz"),
        ("DB_lifting_arm_R2a_naive", ad / "DB__standing-lifting_arm/R2a_DB_pos_naive_bbox_s42.npz"),
        ("DB_lifting_arm_R3_pos_dir", ad / "DB__standing-lifting_arm/R3_DB_pos_dir_s42.npz"),
        ("DB_lifting_arm_R5_guided", ad / "DB__standing-lifting_arm/R5_DB_ik_topx_guided_s42.npz"),
        ("DB_tpose_arms_R5_guided", ad / "DB__tpose-arms/R5_DB_ik_topx_guided_s42.npz"),
    ]
    jobs = []
    for tag, src in candidates:
        if src.exists():
            jobs.append({"name": tag, "npz": str(src), "out_dir": str(ad / "blender" / tag)})
    jobs_p = EXP / "scripts/blender_jobs.json"
    audit_p = EXP / "metrics/blender_export_audit.json"
    jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"[Blender] Exporting {len(jobs)} editable animations...", flush=True)
    cmd = [BLENDER, "--background", "--python", str(EXPORTER), "--", str(jobs_p), str(audit_p)]
    subprocess.run(cmd, check=True)
    print(f"[Blender] Done -> {audit_p}", flush=True)


if __name__ == "__main__":
    main()
