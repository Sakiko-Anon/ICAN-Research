"""Stage 5: Long-sequence tests (120, 180, 240 frames / full Simple_Test videos <=240f, no speed warping!).

Compares on the 6 real Simple_Test M5_direct_ik sequences (115f-221f, all fit inside TopX's native 240f window!):
  - B1_slerp (deterministic linear SLERP)
  - B2_pchip (deterministic smooth PCHIP, unwrapped)
  - U_M2_unimate_stitched (existing UniMate multi-window dense stitch from 20261220)
  - U_M3_unimate_stitched (existing UniMate multi-window sparse stitch from 20261220)
  - T2_topx_dense (custom TopX single-window dense lock)
  - T3_topx_sparse (custom TopX single-window sparse stride-8, pure noise)
  - T4_topx_pchip_t075 (custom TopX single-window sparse stride-8, PCHIP init + partial Flow Matching)
  - Also evaluates exact length slices (120f / 180f / 221f<=240f) to inspect VRAM & runtime scaling!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/d/Projects/SSH/ican")
SCRIPT_DIR = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/scripts"
REF_SCRIPTS = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REF_SCRIPTS))
sys.path.insert(0, str(ROOT / "topx/TopX-OOD-Code"))

from box2topx_adapter import (  # noqa: E402
    build_condition_mask,
    build_zero_leakage_interp,
    decode_motion,
    encode_motion,
    export_animation,
    fk_xbot,
    load_xbot52_rig,
    quat_geodesic_deg,
    sample_conditioned,
)
from common_refinement import kinematic_correct_r5  # noqa: E402
from scripts.generate import load_model  # noqa: E402

CKPT = ROOT / "topx/models/topx.pt"
D2_DIR = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/animations"
OUT = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"

D2_CLIPS = ["standing-idle", "standing-lifting_arm", "standing-bending_elbow", "standing-arm-elbow", "standing-leg-knee", "tpose-arms"]


def stride8_kfs(T: int) -> list[int]:
    kfs = list(range(0, T, 8))
    if kfs[-1] != T - 1:
        kfs.append(T - 1)
    return kfs


def eval_long_metrics(pos, lrot, ref_pos, ref_lrot, parents, obs_frames, fps=30.0):
    T = min(len(pos), len(ref_pos))
    pos, lrot = pos[:T], lrot[:T]
    ref_pos, ref_lrot = ref_pos[:T], ref_lrot[:T]
    pos_rel = pos - pos[:, 0:1]
    ref_rel = ref_pos - ref_pos[:, 0:1]
    obs_mask = np.zeros(T, dtype=bool)
    obs_mask[obs_frames] = True
    unk = ~obs_mask

    def rms(a, b, sl):
        if not np.any(sl):
            return 0.0
        return round(float(np.sqrt(np.mean(np.sum((a[sl] - b[sl]) ** 2, axis=-1)))), 6)

    has_child = np.isin(np.arange(52), parents[1:])
    rot_all = round(float(quat_geodesic_deg(lrot[:, has_child], ref_lrot[:, has_child]).mean()), 4)
    rot_unk = round(float(quat_geodesic_deg(lrot[unk][:, has_child], ref_lrot[unk][:, has_child]).mean()), 4) if np.any(unk) else 0.0
    jerk = np.diff(pos_rel, n=3, axis=0) * (fps ** 3)
    jerk95 = round(float(np.percentile(np.linalg.norm(jerk, axis=-1), 95)), 2)
    root_drift = round(float(np.sqrt(np.mean(np.sum((pos[:, 0] - ref_pos[:, 0]) ** 2, axis=-1)))), 6)
    max_step = round(float(np.max(np.sqrt(np.mean(np.sum(np.diff(pos_rel, axis=0) ** 2, axis=-1), axis=-1)))), 6)
    bl_ref = np.linalg.norm(ref_pos[:, 1:] - ref_pos[:, parents[1:]], axis=-1)
    bl_got = np.linalg.norm(pos[:, 1:] - pos[:, parents[1:]], axis=-1)
    bl_err = round(float(np.max(np.abs(bl_got - bl_ref))), 6)
    # UniMate seam jump (every 60f boundary: 59->60, 119->120, 179->180)
    steps = np.sqrt(np.mean(np.sum(np.diff(pos_rel, axis=0) ** 2, axis=-1), axis=-1))
    seams = [t for t in (59, 119, 179) if t < len(steps)]
    seam_jump = round(float(max(steps[t] for t in seams)) if seams else 0.0, 6)
    return {
        "frames": int(T),
        "kf_fk_rel_bu": rms(pos_rel, ref_rel, obs_mask),
        "nkf_fk_rel_bu": rms(pos_rel, ref_rel, unk),
        "all_fk_rel_bu": rms(pos_rel, ref_rel, np.ones(T, bool)),
        "all_fk_world_bu": rms(pos, ref_pos, np.ones(T, bool)),
        "rot_all_deg": rot_all,
        "rot_unk_deg": rot_unk,
        "jerk_p95": jerk95,
        "root_drift_bu": root_drift,
        "max_frame_step_bu": max_step,
        "unimate_60f_seam_step_bu": seam_jump,
        "bone_len_max_err_bu": bl_err,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t_start", type=float, default=0.75)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rig, joint_sem, zero_text = load_xbot52_rig()
    model, ca, _ = load_model(str(CKPT), device)
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    names = rig["joint_names"]

    out_dir = OUT / "runs/stage5_longseq"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    # 1) Full-length single-window comparison on all 6 Simple_Test videos (115f-221f <= 240f!)
    print(f"=== Stage 5a: Full-length Simple_Test Single-Window TopX vs UniMate Stitched vs SLERP/PCHIP (t_start={args.t_start}) ===")
    for cname in D2_CLIPS:
        m5 = np.load(D2_DIR / cname / "M5_direct_ik/motion.npz", allow_pickle=True)
        rpos = m5["global_positions"].astype(np.float64)
        rquat = m5["local_rotations"].astype(np.float64)
        T = rpos.shape[0]
        assert T <= 240, f"{cname} exceeds 240f: {T}"
        kfs = stride8_kfs(T)
        om_s = np.zeros((T, 52), dtype=bool)
        om_s[kfs, :] = True

        # Zero-leakage obs arrays
        obs_r = np.full((T, 3), np.nan, dtype=np.float64)
        obs_q = np.full((T, 52, 4), np.nan, dtype=np.float64)
        obs_r[kfs] = rpos[kfs, 0]
        obs_q[kfs] = rquat[kfs]

        # Deterministic baselines
        for bname, mode in [("B1_slerp", "slerp"), ("B2_pchip", "pchip")]:
            ir, iq = build_zero_leakage_interp(obs_r, obs_q, om_s, mode=mode)
            ip = fk_xbot(ir, iq, rig)
            res[f"{cname}|full|sparse|{bname}"] = {**eval_long_metrics(ip, iq, rpos, rquat, parents, kfs), "elapsed_s": 0.0, "peak_vram_mb": 0.0, "clip": cname, "method": bname}

        # Existing UniMate multi-window stitched baselines (M2 dense, M3 sparse)
        for udir, mlabel in [
            ("M2_unimate_dense_full_s42", "U_M2_dense_stitch_s42"),
            ("M2_unimate_dense_full_s43", "U_M2_dense_stitch_s43"),
            ("M3_unimate_sparse_full_s42", "U_M3_sparse_stitch_s42"),
            ("M3_unimate_sparse_full_s43", "U_M3_sparse_stitch_s43"),
        ]:
            up = D2_DIR / cname / udir / "motion.npz"
            if up.exists():
                uz = np.load(up, allow_pickle=True)
                res[f"{cname}|full|{mlabel}"] = {
                    **eval_long_metrics(uz["global_positions"].astype(np.float64), uz["local_rotations"].astype(np.float64), rpos, rquat, parents, kfs),
                    "clip": cname, "method": mlabel,
                }

        # TopX single-window dense & sparse
        enc_dense = encode_motion(rpos[:, 0], rquat, rig)
        cm_dense = build_condition_mask(np.ones((T, 52), bool), channels="full")

        ir_p, iq_p = build_zero_leakage_interp(obs_r, obs_q, om_s, mode="pchip")
        enc_p = encode_motion(ir_p, iq_p, rig)
        cm_sp = build_condition_mask(om_s, channels="pos_rot_root", lock_vel_on_contiguous=False)

        for mlabel, enc_c, cm_c, ts_val in [
            ("T2_topx_dense", enc_dense, cm_dense, 0.0),
            ("T3_topx_sparse", enc_p, cm_sp, 0.0),
            (f"T4_topx_pchip_t{int(round(args.t_start*100)):03d}", enc_p, cm_sp, args.t_start),
        ]:
            for seed in (42, 43):
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                seg, meta = sample_conditioned(
                    model, ca, rig, zero_text, joint_sem, T,
                    seed=seed, steps=args.steps, cfg_text=1.0,
                    cond_norm=enc_c["norm"], cond_mask=cm_c,
                    init_norm=(enc_c["norm"] if ts_val > 0 else None),
                    t_start=ts_val, device=device,
                )
                dt = time.perf_counter() - t0
                vram = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
                dec = decode_motion(seg, rig, origin_xz=enc_c["origin_xz"], ground_shift_y=enc_c["ground_shift_y"])
                mt = eval_long_metrics(dec["positions_fk"], dec["local_quat_wxyz"], rpos, rquat, parents, list(range(T)) if mlabel == "T2_topx_dense" else kfs)
                mt.update({
                    "direct_minus_fk_rms_bu": round(float(np.sqrt(np.mean(np.sum((dec["positions_direct"] - dec["positions_fk"]) ** 2, axis=-1)))), 6),
                    "degenerate_6d_count": int(np.asarray(dec["degenerate_6d"]).sum()),
                    "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram, 1),
                    "clip": cname, "method": mlabel, "seed": seed, "is_official_native": False,
                })
                res[f"{cname}|full|{mlabel}|s{seed}"] = mt
                if seed == 42:
                    export_animation(out_dir / f"{cname}_{mlabel}_s42.npz", rig, dec, meta)
                    if mlabel.startswith("T4_"):
                        r5_p, r5_q = kinematic_correct_r5(dec["local_quat_wxyz"], dec["positions_fk"][:, 0], iq_p, ir_p, kfs, offsets, parents, blend_k=3, smooth_win=5)
                        mt5 = eval_long_metrics(r5_p, r5_q, rpos, rquat, parents, kfs)
                        mt5.update({"direct_minus_fk_rms_bu": 0.0, "degenerate_6d_count": 0, "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram, 1), "clip": cname, "method": f"{mlabel}_R5", "seed": seed, "is_official_native": False})
                        res[f"{cname}|full|{mlabel}_R5|s{seed}"] = mt5
                        np.savez(out_dir / f"{cname}_{mlabel}_R5_s42.npz", global_positions=r5_p, positions_fk=r5_p, positions_direct=r5_p, local_rotations=r5_q, joint_names=np.array(names), parents=parents.astype(np.int32), tpos_offsets=offsets.astype(np.float64), fps=np.array(30))
        print(f"  done {cname} (T={T}f): T2_all={res[f'{cname}|full|T2_topx_dense|s42']['all_fk_rel_bu']:.4f} T3_nkf={res[f'{cname}|full|T3_topx_sparse|s42']['nkf_fk_rel_bu']:.4f} T4_nkf={res[f'{cname}|full|T4_topx_pchip_t{int(round(args.t_start*100)):03d}|s42']['nkf_fk_rel_bu']:.4f} VRAM={res[f'{cname}|full|T3_topx_sparse|s42']['peak_vram_mb']:.0f}MB t={res[f'{cname}|full|T3_topx_sparse|s42']['elapsed_s']:.1f}s", flush=True)

    # 2) Explicit 120 / 180 / 240 frame scaling benchmark (on X-Bot 52, official native path + T1)
    print("\n=== Stage 5b: Native TopX 120 / 180 / 240 Frame VRAM & Runtime Scaling ===")
    scaling = []
    for L in (60, 120, 180, 240):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        seg, meta = sample_conditioned(model, ca, rig, zero_text, joint_sem, L, seed=42, steps=args.steps, cfg_text=1.0, device=device)
        dt = time.perf_counter() - t0
        vram = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
        dec = decode_motion(seg, rig)
        gap = float(np.max(np.abs(dec["positions_direct"] - dec["positions_fk"])) / rig["s_rig"])
        row = {"frames": L, "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram, 1), "direct_minus_fk_max_over_srig": round(gap, 4), "degenerate_6d": int(np.asarray(dec["degenerate_6d"]).sum())}
        scaling.append(row)
        print(f"  T1 native L={L:3d}f: t={dt:5.2f}s peak_vram={vram:6.1f}MB |dir-fk|/s={gap:.4f}")

    out_p = OUT / "metrics/stage5_longseq.json"
    out_p.write_text(json.dumps({"full_length_D2": res, "native_length_scaling": scaling}, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
