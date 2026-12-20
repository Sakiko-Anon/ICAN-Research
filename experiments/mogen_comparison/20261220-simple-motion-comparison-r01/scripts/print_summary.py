import json
from pathlib import Path
import numpy as np

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
m = json.loads((EXP / "metrics/all_metrics.json").read_text(encoding="utf-8"))
methods = ["M1_s42", "M1_s43", "M2_s42", "M2_s43", "M3_s42", "M3_s43", "M4_mav2", "M5_ik", "M6_lin", "M7_smt"]

print("=== FULL SUMMARY (mean across 6 videos) ===")
print(f"{'Method':8s} | {'Hips0Y':>6s} | {'Inact':>6s} | {'RootDr':>6s} | {'JerkP95':>8s} | {'StepMax':>7s} | {'BoneErr':>8s} | {'EE_vsM5':>7s} | {'IdleLimb':>8s}")
print("-" * 86)
for k in methods:
    rows = [m["full"][v][k] for v in m["full"] if k in m["full"][v]]
    mov = [m["full"][v][k] for v in m["full"] if v != "standing-idle" and k in m["full"][v]]
    idl = m["full"]["standing-idle"][k]
    idl_limb = max(idl["disp_L_arm"], idl["disp_R_arm"], idl["disp_L_leg"], idl["disp_R_leg"])
    print(
        f"{k:8s} | "
        f"{np.mean([r['hips0_y'] for r in rows]):6.3f} | "
        f"{np.mean([r['inactive_max_disp'] for r in rows]):6.3f} | "
        f"{np.mean([r['root_drift_max'] for r in rows]):6.3f} | "
        f"{np.mean([r['jerk_p95'] for r in rows]):8.1f} | "
        f"{np.mean([r['step_max'] for r in rows]):7.3f} | "
        f"{max([r['bone_len_err_max'] for r in rows]):8.5f} | "
        f"{np.mean([r['proxy_ee_rms_vs_M5'] for r in mov]):7.3f} | "
        f"{idl_limb:8.3f}"
    )

print("\n=== WIN60 SUMMARY (single 60-frame window, NO stitching!) ===")
print(f"{'Method':8s} | {'Inact':>6s} | {'RootDr':>6s} | {'JerkP95':>8s} | {'StepMax':>7s} | {'EE_vsM5':>7s} | {'RIC_RMS':>7s} | {'FK_RMS':>7s}")
print("-" * 80)
for k in methods:
    rows = [m["win60"][v][k] for v in m["win60"] if k in m["win60"][v]]
    mov = [m["win60"][v][k] for v in m["win60"] if v != "standing-idle" and k in m["win60"][v]]
    rics = [r["ric_rms"] for r in rows if r.get("ric_rms") is not None]
    fks = [r["fk_rel_rms"] for r in rows if r.get("fk_rel_rms") is not None]
    ric_s = f"{np.mean(rics):7.4f}" if rics else "    N/A"
    fk_s = f"{np.mean(fks):7.4f}" if fks else "    N/A"
    print(
        f"{k:8s} | "
        f"{np.mean([r['inactive_max_disp'] for r in rows]):6.3f} | "
        f"{np.mean([r['root_drift_max'] for r in rows]):6.3f} | "
        f"{np.mean([r['jerk_p95'] for r in rows]):8.1f} | "
        f"{np.mean([r['step_max'] for r in rows]):7.3f} | "
        f"{np.mean([r['proxy_ee_rms_vs_M5'] for r in mov]):7.3f} | "
        f"{ric_s} | {fk_s}"
    )

print("\n=== PER-VIDEO FULL SEAM JUMPS (UniMate M2/M3) ===")
for v in m["full"]:
    parts = []
    for k in ["M2_s42", "M2_s43", "M3_s42", "M3_s43"]:
        r = m["full"][v][k]
        parts.append(f"{k}:seams={r.get('n_seams',0)},jump={r.get('seam_ee_jump_max',0):.3f}")
    print(f"{v:22s}: " + " | ".join(parts))

print("\n=== TIMING & PEAK VRAM ===")
for stage, globp in [("Pi3", "logs/mocap/*_pi3.json"), ("SAM2", "logs/mocap/*_sam2.json"), ("CoTracker", "logs/mocap/*_cotracker.json")]:
    ds = [json.loads(f.read_text()) for f in EXP.glob(globp)]
    if ds:
        print(f"{stage:10s}: n={len(ds):2d}, mean_s={np.mean([d['elapsed_s'] for d in ds]):6.1f}, max_vram_MiB={max([d['peak_allocated_mib'] for d in ds]):5.0f}")
m1s = [json.loads(f.read_text()) for f in EXP.glob("intermediate/*/dancingbox_m1_*/status.json")]
print(f"{'M1_DBox':10s}: n={len(m1s):2d}, mean_s={np.mean([d['elapsed_s'] for d in m1s]):6.1f}, max_vram_MiB={max([d['peak_allocated_mib'] for d in m1s]):5.0f}")
u_w = [json.loads(f.read_text()) for f in EXP.glob("animations/*/M*_win60_*/status.json")]
u_f = [json.loads(f.read_text()) for f in EXP.glob("animations/*/M*_full_*/status.json")]
print(f"{'Uni_win60':10s}: n={len(u_w):2d}, mean_s={np.mean([d['elapsed_s'] for d in u_w]):6.1f}, max_vram_MiB={max([d['peak_allocated_mib'] for d in u_w]):5.0f}")
print(f"{'Uni_full':10s}: n={len(u_f):2d}, mean_s={np.mean([d['elapsed_s'] for d in u_f]):6.1f}, max_vram_MiB={max([d['peak_allocated_mib'] for d in u_f]):5.0f}")
mv = [json.loads(f.read_text()) for f in EXP.glob("logs/mav2/*_timing.json")]
print(f"{'M4_MAV2':10s}: n={len(mv):2d}, mean_s={np.mean([d['elapsed_s'] for d in mv]):6.1f}")
