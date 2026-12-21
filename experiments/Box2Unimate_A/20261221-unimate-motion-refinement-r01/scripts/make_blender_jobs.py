#!/usr/bin/env python3
"""Build Blender export job JSON for 12 representative assets across D1/D3-dev/D3-test."""
import json
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
jobs = [
    ("N01_walk_G3_R2_s42",         EXP / "runs/refinement/dev/N01_walk/G3_30_R2_pure_noise_s42/raw_outputs.npz"),
    ("N01_walk_G3_R4_t075_s42",    EXP / "runs/refinement/dev/N01_walk/G3_30_R4_pchip_low075_s42/raw_outputs.npz"),
    ("N01_walk_G3_R5_t075_s42",    EXP / "runs/refinement/dev/N01_walk/G3_30_R4_pchip_low075_s42/r5_outputs.npz"),
    ("N06_swing_G3_R2_s42",        EXP / "runs/refinement/dev/N06_arm_swing_step/G3_30_R2_pure_noise_s42/raw_outputs.npz"),
    ("N06_swing_G3_R4_t025_s42",   EXP / "runs/refinement/dev/N06_arm_swing_step/G3_30_R4_pchip_high025_s42/raw_outputs.npz"),
    ("N06_swing_K3_R4_t075_s42",   EXP / "runs/refinement/dev/N06_arm_swing_step/K3_9_R4_pchip_low075_s42/raw_outputs.npz"),
    ("N07_run_G4_R2_s42",          EXP / "runs/refinement/test/N07_run/G4_45_R2_pure_noise_s42/raw_outputs.npz"),
    ("N07_run_G4_R4_t075_s42",     EXP / "runs/refinement/test/N07_run/G4_45_R4_pchip_t075_s42/raw_outputs.npz"),
    ("N12_punch_G3_R2_s42",        EXP / "runs/refinement/test/N12_punch_kick/G3_30_R2_pure_noise_s42/raw_outputs.npz"),
    ("N12_punch_G3_R4_t075_s42",   EXP / "runs/refinement/test/N12_punch_kick/G3_30_R4_pchip_t075_s42/raw_outputs.npz"),
    ("N12_punch_G3_R5_t075_s42",   EXP / "runs/refinement/test/N12_punch_kick/G3_30_R4_pchip_t075_s42/r5_outputs.npz"),
    ("S03_arm_K3_R4_t075_s42",     EXP / "runs/refinement/dev/S03_left_arm_raise/K3_9_R4_pchip_low075_s42/raw_outputs.npz"),
]
out = [{"npz": str(p), "out_dir": str(EXP / "animations" / name), "fps": 30} for name, p in jobs if p.exists()]
(EXP / "configs/blender_export_jobs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"[Jobs] Wrote {len(out)} Blender export jobs")
