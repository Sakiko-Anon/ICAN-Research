#!/usr/bin/env python3
"""Summarize Exp 3 Dev Set (R0-R5 across t_start) to freeze params for Held-Out Test Set."""
import json
from pathlib import Path
import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
e1c = json.loads((EXP / "metrics/exp1_cpu_baselines.json").read_text(encoding="utf-8"))
e2c = json.loads((EXP / "metrics/exp2_cpu_baselines.json").read_text(encoding="utf-8"))
ed = json.loads((EXP / "metrics/exp3_dev.json").read_text(encoding="utf-8"))
dev_clips = sorted({k.split("|")[0] for k in ed.keys()})
print("Dev clips:", dev_clips)

for task in ("K3_9", "G3_30"):
    print(f"\n=== DEV SUMMARY: {task} (6 clips, mean over seeds 42/43) ===")
    print(f"{'Method':26s} {'nkf_fk':>8s} {'rot_d':>7s} {'bdry':>8s} {'jerk95':>9s} {'vel_e':>8s} {'fslide':>8s}")
    if task == "K3_9":
        r0 = [e1c[c]["runs"]["K3_9|B1_slerp"] for c in dev_clips]
        r1 = [e1c[c]["runs"]["K3_9|B2_pchip"] for c in dev_clips]
    else:
        r0 = [e2c[c]["runs"]["G3_30|full_body|B1_slerp"] for c in dev_clips]
        r1 = [e2c[c]["runs"]["G3_30|full_body|B2_pchip"] for c in dev_clips]
    for lbl, arr in [("R0_SLERP", r0), ("R1_PCHIP", r1)]:
        print(f"{lbl:26s} {np.mean([x['nkf_fk_all_rel_bu'] for x in arr]):8.4f} "
              f"{np.mean([x['nkf_rot_mean_deg'] for x in arr]):7.2f} "
              f"{np.mean([x['boundary_jump_bu'] for x in arr]):8.4f} "
              f"{np.mean([x['jerk_p95'] for x in arr]):9.1f} "
              f"{np.mean([x['velocity_err_bu_s'] for x in arr]):8.4f} "
              f"{np.mean([x['foot_sliding_bu_s'] for x in arr]):8.4f}")
    mtags = sorted({k.split("|")[2] for k in ed.keys() if k.split("|")[1] == task})
    for mt in mtags:
        arr = [v for k, v in ed.items() if k.split("|")[1] == task and k.split("|")[2] == mt]
        print(f"{mt:26s} {np.mean([x['nkf_fk_all_rel_bu'] for x in arr]):8.4f} "
              f"{np.mean([x['nkf_rot_mean_deg'] for x in arr]):7.2f} "
              f"{np.mean([x['boundary_jump_bu'] for x in arr]):8.4f} "
              f"{np.mean([x['jerk_p95'] for x in arr]):9.1f} "
              f"{np.mean([x['velocity_err_bu_s'] for x in arr]):8.4f} "
              f"{np.mean([x['foot_sliding_bu_s'] for x in arr]):8.4f}")

print("\n=== PER-CLIP G3_30 WIN CHECK: R4_pchip_* vs R1_PCHIP ===")
for c in dev_clips:
    p_base = e2c[c]["runs"]["G3_30|full_body|B2_pchip"]["nkf_fk_all_rel_bu"]
    vals = {
        ts: np.mean([ed[f"{c}|G3_30|R4_pchip_{ts}|s{s}"]["nkf_fk_all_rel_bu"] for s in (42, 43)])
        for ts in ("low075", "med050", "high025")
    }
    print(f"  {c:20s}: R1_PCHIP={p_base:.4f} | low075={vals['low075']:.4f} med050={vals['med050']:.4f} high025={vals['high025']:.4f}")
