#!/usr/bin/env python3
"""Create Blender export job list & call verified export_blender_topx.py for 20261222-topx-semantic-encoding-llama3-r01."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/mnt/d/Projects/SSH/ican")
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01"
EXPORTER = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts/export_blender_topx.py"
BLENDER = "/home/felix/bin/blender"


def main():
    candidates = [
        ("native_left_arm_raise_obj_s42", EXP / "runs/native_text/xbot_left_arm_raise_obj_s42.npz"),
        ("native_right_arm_raise_obj_s42", EXP / "runs/native_text/xbot_right_arm_raise_obj_s42.npz"),
        ("native_right_leg_knee_obj_s42", EXP / "runs/native_text/xbot_right_leg_knee_obj_s42.npz"),
        ("ablation_A_cached_zero_cfg1_s42", EXP / "runs/semantic_ablation/xbot_left_arm_raise_obj_A_cached_zero_cfg1_s42.npz"),
        ("ablation_B_cached_llama3_cfg2_s42", EXP / "runs/semantic_ablation/xbot_left_arm_raise_obj_B_cached_text_cfg2_s42.npz"),
        ("ablation_C_native_zero_cfg1_s42", EXP / "runs/semantic_ablation/xbot_left_arm_raise_obj_C_native_zero_cfg1_s42.npz"),
        ("ablation_D_native_llama3_cfg2_s42", EXP / "runs/semantic_ablation/xbot_left_arm_raise_obj_D_native_text_cfg2_s42.npz"),
        ("retest_lifting_arm_K3_9_T3_full_sem_s42", EXP / "runs/box2topx_semantic_retest/standing-lifting_arm_K3_9_T3_full_sem_s42.npz"),
        ("retest_lifting_arm_K3_9_T4_R5_full_sem_s42", EXP / "runs/box2topx_semantic_retest/standing-lifting_arm_K3_9_T4_R5_full_sem_s42.npz"),
        ("retest_N07_run_K3_9_T3_full_sem_s42", EXP / "runs/box2topx_semantic_retest/N07_run_K3_9_T3_full_sem_s42.npz"),
        ("retest_N07_run_K3_9_T4_R5_full_sem_s42", EXP / "runs/box2topx_semantic_retest/N07_run_K3_9_T4_R5_full_sem_s42.npz"),
        ("retest_N12_punch_kick_G3_30_T4_R5_full_sem_s42", EXP / "runs/box2topx_semantic_retest/N12_punch_kick_G3_30_T4_R5_full_sem_s42.npz"),
    ]
    jobs = []
    for name, npz_p in candidates:
        if npz_p.exists():
            jobs.append({"npz": str(npz_p), "out_dir": str(EXP / "animations" / name), "fps": 30})
    job_p = EXP / "scripts/blender_jobs.json"
    audit_p = EXP / "metrics/blender_export_audit.json"
    job_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"[Blender] Exporting {len(jobs)} assets...", flush=True)
    subprocess.run([BLENDER, "--background", "--python", str(EXPORTER), "--", str(job_p), str(audit_p)], check=True)


if __name__ == "__main__":
    main()
