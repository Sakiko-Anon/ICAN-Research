#!/usr/bin/env python3
"""Print crisp held-out test set (N07-N12, 4 seeds) summary tables & seed variance."""
import json
from pathlib import Path
import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
e1c = json.loads((EXP / "metrics/exp1_cpu_baselines.json").read_text(encoding="utf-8"))
e2c = json.loads((EXP / "metrics/exp2_cpu_baselines.json").read_text(encoding="utf-8"))
et = json.loads((EXP / "metrics/exp3_test.json").read_text(encoding="utf-8"))
clips = sorted({k.split("|")[0] for k in et.keys()})
tasks = ["K3_9", "G2_20", "G3_30", "G4_45"]
out = {}

for tk in tasks:
    print(f"\n=== HELD-OUT TEST SET (N07-N12, 4 seeds): {tk} ===")
    print(f"{'Method':24s} {'nkf_fk':>8s} {'rot_d':>7s} {'bdry':>8s} {'jerk95':>9s} {'vel_e':>8s} {'fslide':>8s} {'kf_err':>7s} {'seed_sd':>8s} {'time_s':>7s}")
    if tk == "K3_9":
        r0 = [e1c[c]["runs"]["K3_9|B1_slerp"] for c in clips]
        r1 = [e1c[c]["runs"]["K3_9|B2_pchip"] for c in clips]
    else:
        r0 = [e2c[c]["runs"][f"{tk}|full_body|B1_slerp"] for c in clips]
        r1 = [e2c[c]["runs"][f"{tk}|full_body|B2_pchip"] for c in clips]
    out[tk] = {}
    for lbl, arr in [("R0_SLERP", r0), ("R1_PCHIP", r1)]:
        rec = {
            "nkf_fk": round(float(np.mean([x["nkf_fk_all_rel_bu"] for x in arr])), 4),
            "rot_d": round(float(np.mean([x["nkf_rot_mean_deg"] for x in arr])), 2),
            "bdry": round(float(np.mean([x["boundary_jump_bu"] for x in arr])), 4),
            "jerk95": round(float(np.mean([x["jerk_p95"] for x in arr])), 1),
            "vel_e": round(float(np.mean([x["velocity_err_bu_s"] for x in arr])), 4),
            "fslide": round(float(np.mean([x["foot_sliding_bu_s"] for x in arr])), 4),
            "kf_err": round(float(np.mean([x["kf_fk_all_rel_bu"] for x in arr])), 4),
            "seed_sd": 0.0,
            "time_s": 0.0,
        }
        out[tk][lbl] = rec
        print(f"{lbl:24s} {rec['nkf_fk']:8.4f} {rec['rot_d']:7.2f} {rec['bdry']:8.4f} {rec['jerk95']:9.1f} {rec['vel_e']:8.4f} {rec['fslide']:8.4f} {rec['kf_err']:7.4f} {rec['seed_sd']:8.4f} {rec['time_s']:7.2f}")

    mtags = ["R2_pure_noise", "R2_pure_noise_R5", "R3_slerp_t075", "R3_slerp_t075_R5", "R4_pchip_t075", "R4_pchip_t075_R5"]
    for mt in mtags:
        arr = [v for k, v in et.items() if k.split("|")[1] == tk and k.split("|")[2] == mt]
        sds = [float(np.std([et[f"{c}|{tk}|{mt}|s{s}"]["nkf_fk_all_rel_bu"] for s in (42, 43, 44, 45)])) for c in clips]
        ts = [x["elapsed_s"] for x in arr if "elapsed_s" in x]
        rec = {
            "nkf_fk": round(float(np.mean([x["nkf_fk_all_rel_bu"] for x in arr])), 4),
            "rot_d": round(float(np.mean([x["nkf_rot_mean_deg"] for x in arr])), 2),
            "bdry": round(float(np.mean([x["boundary_jump_bu"] for x in arr])), 4),
            "jerk95": round(float(np.mean([x["jerk_p95"] for x in arr])), 1),
            "vel_e": round(float(np.mean([x["velocity_err_bu_s"] for x in arr])), 4),
            "fslide": round(float(np.mean([x["foot_sliding_bu_s"] for x in arr])), 4),
            "kf_err": round(float(np.mean([x["kf_fk_all_rel_bu"] for x in arr])), 4),
            "seed_sd": round(float(np.mean(sds)), 4),
            "time_s": round(float(np.mean(ts)), 2) if ts else 0.0,
        }
        out[tk][mt] = rec
        print(f"{mt:24s} {rec['nkf_fk']:8.4f} {rec['rot_d']:7.2f} {rec['bdry']:8.4f} {rec['jerk95']:9.1f} {rec['vel_e']:8.4f} {rec['fslide']:8.4f} {rec['kf_err']:7.4f} {rec['seed_sd']:8.4f} {rec['time_s']:7.2f}")

# Count per-clip wins of R4_pchip_t075 / R5 over R1_PCHIP
print("\n=== PER-CLIP WIN COUNT: R4_pchip_t075 vs R1_PCHIP (nkf_fk) ===")
for tk in tasks:
    wins = []
    for c in clips:
        base = e1c[c]["runs"]["K3_9|B2_pchip"]["nkf_fk_all_rel_bu"] if tk == "K3_9" else e2c[c]["runs"][f"{tk}|full_body|B2_pchip"]["nkf_fk_all_rel_bu"]
        r4m = float(np.mean([et[f"{c}|{tk}|R4_pchip_t075|s{s}"]["nkf_fk_all_rel_bu"] for s in (42, 43, 44, 45)]))
        if r4m < base:
            wins.append(f"{c} ({base:.4f}->{r4m:.4f})")
    print(f"  {tk}: {len(wins)}/6 wins -> {wins}")

(EXP / "metrics/exp3_test_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
