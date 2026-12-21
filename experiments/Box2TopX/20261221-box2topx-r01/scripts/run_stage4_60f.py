"""Stage 4: 60-frame fair comparison for Box2TopX (T2/T3/T4) vs B1/B2/U1/U2 baselines.

Strictly reuses:
  - Exact D1 (8 synthetic), D2 (6 Simple_Test M5 win60 proxy), D3 (12 DancingBox HumanML3D clips)
  - Exact dev/test split: D3_dev (N01-N06), D3_test (N07-N12 held out)
  - Exact keyframes (K3_9 = [0,8,16,24,32,40,48,56,59]), gap bounds (G2_20, G3_30, G4_45), limb chains
  - Exact metrics from 20261221-unimate-motion-refinement-r01/scripts/common_refinement.py
  - Zero data leakage: hidden frames are NEVER used in init, smoother, origin_xz, or condition!
  - Explicitly labels T2/T3/T4 as CUSTOM ADAPTER EXTENSIONS (not official TopX native).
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
    load_xbot52_rig,
    sample_conditioned,
)
from common_refinement import (  # noqa: E402
    LEFT_ARM_CHAIN,
    RIGHT_LEG_CHAIN,
    eval_refinement_metrics,
    kinematic_correct_r5,
    make_gap_observed_indices,
    make_keyframe_indices,
)
from scripts.generate import load_model  # noqa: E402

CKPT = ROOT / "topx/models/topx.pt"
OUT = ROOT / "experiments/Box2TopX/20261221-box2topx-r01"
SYN_DIR = ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded"
D2_DIR = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/animations"
D3_DIR = ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/inputs/natural_motion"

SMOKE_CLIPS = ["S02_standing_idle", "S03_left_arm_raise", "S04_left_elbow_bend", "N01_walk", "N03_jump", "N06_arm_swing_step"]
D3_DEV = ["N01_walk", "N02_squat", "N03_jump", "N04_wave", "N05_turn", "N06_arm_swing_step"]
D3_TEST = ["N07_run", "N08_walk_turn", "N09_squat_hold", "N10_jump_forward", "N11_wave_left", "N12_punch_kick"]
D2_CLIPS = ["standing-idle", "standing-lifting_arm", "standing-bending_elbow", "standing-arm-elbow", "standing-leg-knee", "tpose-arms"]


def load_clip(name: str):
    if name.startswith("S"):
        z = np.load(SYN_DIR / f"{name}.npz", allow_pickle=True)
        return "D1_synthetic", z["gt_global_positions"][:60].astype(np.float64), z["gt_local_rotations"][:60].astype(np.float64)
    if name.startswith("N"):
        z = np.load(D3_DIR / f"{name}.npz", allow_pickle=True)
        return ("D3_dev" if name in D3_DEV else "D3_test"), z["global_positions"][:60].astype(np.float64), z["local_rotations"][:60].astype(np.float64)
    z = np.load(D2_DIR / name / "M5_direct_ik_win60/motion.npz", allow_pickle=True)
    return "D2_real_m5_proxy", z["global_positions"][:60].astype(np.float64), z["local_rotations"][:60].astype(np.float64)


def extra_topx_metrics(dec: dict, ref_pos: np.ndarray, parents: np.ndarray) -> dict:
    p_fk = dec["positions_fk"][:60]
    p_dir = dec["positions_direct"][:60]
    dgap = p_dir - p_fk
    bl_ref = np.linalg.norm(ref_pos[:60, 1:] - ref_pos[:60, parents[1:]], axis=-1)
    bl_got = np.linalg.norm(p_fk[:, 1:] - p_fk[:, parents[1:]], axis=-1)
    root_drift = float(np.sqrt(np.mean(np.sum((p_fk[:, 0] - ref_pos[:60, 0]) ** 2, axis=-1))))
    return {
        "direct_minus_fk_rms_bu": round(float(np.sqrt(np.mean(np.sum(dgap ** 2, axis=-1)))), 6),
        "direct_minus_fk_max_bu": round(float(np.max(np.abs(dgap))), 6),
        "degenerate_6d_count": int(np.asarray(dec["degenerate_6d"]).sum()),
        "root_drift_bu": round(root_drift, 6),
        "bone_len_max_err_bu": round(float(np.max(np.abs(bl_got - bl_ref))), 6),
        "min_y_bu": round(float(np.min(p_fk[..., 1])), 6),
    }


def make_obs_arrays(ref_pos, ref_quat, obs_mask):
    """Explicitly poison unobserved entries with NaN to guarantee zero leakage."""
    obs_root = np.full((60, 3), np.nan, dtype=np.float64)
    obs_quat = np.full((60, 52, 4), np.nan, dtype=np.float64)
    obs_root[obs_mask[:, 0]] = ref_pos[obs_mask[:, 0], 0]
    obs_quat[obs_mask] = ref_quat[obs_mask]
    return obs_root, obs_quat


def run_one(model, ca, rig, zero_text, joint_sem, clip_name, dataset, ref_pos, ref_quat,
            cond_label, obs_frames, obs_mask, gap_bounds, active_joints,
            method_label, t_start, seed, steps=50, save_npz_path=None, device="cuda", lock_vel=False, also_r5=False):
    names = rig["joint_names"]
    parents = rig["parents"]
    offsets = rig["tpos_offsets"]
    T, J = obs_mask.shape

    obs_root, obs_quat = make_obs_arrays(ref_pos, ref_quat, obs_mask)
    if np.all(obs_mask):
        init_root, init_quat = ref_pos[:, 0].copy(), ref_quat.copy()
        cm = build_condition_mask(obs_mask, channels="full")
    else:
        init_root, init_quat = build_zero_leakage_interp(obs_root, obs_quat, obs_mask, mode="pchip")
        cm = build_condition_mask(obs_mask, channels="pos_rot_root", lock_vel_on_contiguous=lock_vel)

    enc_init = encode_motion(init_root, init_quat, rig)
    # Build cond_norm STRICTLY from enc_init (zero leakage from hidden frames!)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ts = time.perf_counter()
    seg, meta = sample_conditioned(
        model, ca, rig, zero_text, joint_sem, T,
        seed=seed, steps=steps, cfg_text=1.0,
        cond_norm=enc_init["norm"], cond_mask=cm,
        init_norm=(enc_init["norm"] if t_start > 0 else None),
        t_start=t_start, device=device,
    )
    dt = time.perf_counter() - ts
    vram = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
    dec = decode_motion(seg, rig, origin_xz=enc_init["origin_xz"], ground_shift_y=enc_init["ground_shift_y"])

    m = eval_refinement_metrics(
        dec["positions_fk"], dec["local_quat_wxyz"], ref_pos, ref_quat,
        parents, names, obs_frames, gap_bounds=gap_bounds, active_joints=active_joints, fps=30.0,
    )
    m.update(extra_topx_metrics(dec, ref_pos, parents))
    m.update({
        "dataset": dataset, "clip": clip_name, "condition": cond_label,
        "method": method_label, "seed": seed, "t_start": t_start,
        "elapsed_s": round(dt, 3), "peak_vram_mb": round(vram, 1),
        "is_official_native": False, "locked_fraction": round(meta["locked_fraction"], 4),
    })
    if save_npz_path is not None:
        export_animation(save_npz_path, rig, dec, {**meta, "method": method_label, "condition": cond_label})

    out = {f"{clip_name}|{cond_label}|{method_label}|s{seed}": m}

    if also_r5:
        r5_pos, r5_quat = kinematic_correct_r5(
            dec["local_quat_wxyz"], dec["positions_fk"][:, 0],
            init_quat, init_root, obs_frames, offsets, parents,
            blend_k=3, smooth_win=5, missing_joints=active_joints,
        )
        m5 = eval_refinement_metrics(
            r5_pos, r5_quat, ref_pos, ref_quat,
            parents, names, obs_frames, gap_bounds=gap_bounds, active_joints=active_joints, fps=30.0,
        )
        m5.update({
            "direct_minus_fk_rms_bu": 0.0, "direct_minus_fk_max_bu": 0.0,
            "degenerate_6d_count": 0,
            "root_drift_bu": round(float(np.sqrt(np.mean(np.sum((r5_pos[:, 0] - ref_pos[:, 0]) ** 2, axis=-1)))), 6),
            "bone_len_max_err_bu": 0.0,
            "min_y_bu": round(float(np.min(r5_pos[..., 1])), 6),
            "dataset": dataset, "clip": clip_name, "condition": cond_label,
            "method": f"{method_label}_R5", "seed": seed, "t_start": t_start,
            "elapsed_s": round(dt, 3), "peak_vram_mb": round(vram, 1),
            "is_official_native": False, "locked_fraction": round(meta["locked_fraction"], 4),
        })
        if save_npz_path is not None:
            r5_p = Path(str(save_npz_path).replace(".npz", "_R5.npz"))
            np.savez(
                r5_p, global_positions=r5_pos, positions_fk=r5_pos, positions_direct=r5_pos,
                local_rotations=r5_quat, joint_names=np.array(names), parents=parents.astype(np.int32),
                tpos_offsets=offsets.astype(np.float64), fps=np.array(30),
            )
        out[f"{clip_name}|{cond_label}|{method_label}_R5|s{seed}"] = m5
    return out


def load_or_create(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "dev", "test", "d2", "limb"], required=True)
    ap.add_argument("--t_start", type=float, default=0.75, help="Frozen t_start for test/d2/limb phases")
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rig, joint_sem, zero_text = load_xbot52_rig()
    model, ca, _ = load_model(str(CKPT), device)
    names = rig["joint_names"]
    l_arm_idx = [names.index(f"mixamorig:{n}") for n in LEFT_ARM_CHAIN]
    r_leg_idx = [names.index(f"mixamorig:{n}") for n in RIGHT_LEG_CHAIN]
    # Include finger children in left_arm gap? Match common_refinement.py chain strictly!

    kf9 = make_keyframe_indices(9, 60)
    obs20, lo20, hi20 = make_gap_observed_indices(20, 60)
    obs30, lo30, hi30 = make_gap_observed_indices(30, 60)
    obs45, lo45, hi45 = make_gap_observed_indices(45, 60)

    def body_mask(obs_f):
        m = np.zeros((60, 52), dtype=bool)
        m[obs_f, :] = True
        return m

    def limb_mask(lo, hi, jlist):
        m = np.ones((60, 52), dtype=bool)
        m[lo:hi, jlist] = False
        return m

    out_dir = OUT / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_root = OUT / "runs/stage4_60f"

    if args.phase == "smoke":
        out_p = out_dir / "stage4_smoke.json"
        res = load_or_create(out_p)
        print(f"=== Stage 4 SMOKE ({len(SMOKE_CLIPS)} clips, seeds 42,43) ===")
        for cname in SMOKE_CLIPS:
            ds, rpos, rquat = load_clip(cname)
            for seed in (42, 43):
                # Dense T2
                res.update(run_one(model, ca, rig, zero_text, joint_sem, cname, ds, rpos, rquat,
                                   "Dense", list(range(60)), np.ones((60, 52), bool), None, None,
                                   "T2_dense", 0.0, seed, args.steps,
                                   save_npz_path=(save_root / f"smoke/{cname}_Dense_T2_s{seed}.npz" if seed == 42 else None),
                                   lock_vel=True))
                # Sparse K3_9: T3 (pure noise) + T4 (t=0.25, 0.50, 0.75)
                for mlabel, ts_val in [("T3_sparse", 0.0), ("T4_pchip_t050", 0.50), ("T4_pchip_t075", 0.75)]:
                    res.update(run_one(model, ca, rig, zero_text, joint_sem, cname, ds, rpos, rquat,
                                       "K3_9", kf9, body_mask(kf9), None, None,
                                       mlabel, ts_val, seed, args.steps,
                                       save_npz_path=(save_root / f"smoke/{cname}_K3_9_{mlabel}_s{seed}.npz" if seed == 42 else None),
                                       also_r5=(mlabel == "T4_pchip_t075")))
            # Print compact summary per clip
            for ml in ("T2_dense", "T3_sparse", "T4_pchip_t050", "T4_pchip_t075", "T4_pchip_t075_R5"):
                cl = "Dense" if ml == "T2_dense" else "K3_9"
                ms = [res[f"{cname}|{cl}|{ml}|s{s}"] for s in (42, 43)]
                print(f"  {cname:22s} {cl:5s} {ml:16s} kf={np.mean([x['kf_fk_all_rel_bu'] for x in ms]):.4f} nkf={np.mean([x['nkf_fk_all_rel_bu'] for x in ms]):.4f} dir-fk={np.mean([x['direct_minus_fk_rms_bu'] for x in ms]):.4f} jerk={np.mean([x['jerk_p95'] for x in ms]):7.1f} t={np.mean([x['elapsed_s'] for x in ms]):.2f}s")
            out_p.write_text(json.dumps(res, indent=2))
        print(f"Saved {out_p}")

    elif args.phase == "dev":
        out_p = out_dir / "stage4_dev.json"
        res = load_or_create(out_p)
        clips = sorted(p.stem for p in SYN_DIR.glob("S*.npz")) + D3_DEV
        print(f"=== Stage 4 DEV (D1 + D3_dev = {len(clips)} clips, seeds 42,43) ===")
        for cname in clips:
            ds, rpos, rquat = load_clip(cname)
            # K3_9 sweep across t_start in {0.0 (T3), 0.25, 0.50, 0.75}
            for clabel, obs_f, gbounds in [("K3_9", kf9, None), ("G2_20", obs20, (lo20, hi20)), ("G3_30", obs30, (lo30, hi30)), ("G4_45", obs45, (lo45, hi45))]:
                if ds == "D1_synthetic" and clabel != "K3_9":
                    continue
                if ds == "D1_synthetic" and clabel == "K3_9":
                    mlist = [("T3_sparse", 0.0), ("T4_pchip_t075", 0.75)]
                elif clabel == "K3_9":
                    mlist = [("T3_sparse", 0.0), ("T4_pchip_t025", 0.25), ("T4_pchip_t050", 0.50), ("T4_pchip_t075", 0.75)]
                else:
                    mlist = [("T3_body_gap", 0.0), ("T4_pchip_t050", 0.50), ("T4_pchip_t075", 0.75)]
                for mlabel, ts_val in mlist:
                    for seed in (42, 43):
                        key = f"{cname}|{clabel}|{mlabel}|s{seed}"
                        if key in res:
                            continue
                        sp = save_root / f"dev/{cname}_{clabel}_{mlabel}_s{seed}.npz" if (seed == 42 and cname in ("S03_left_arm_raise", "N01_walk", "N03_jump") and mlabel in ("T3_sparse", "T4_pchip_t075", "T3_body_gap")) else None
                        res.update(run_one(model, ca, rig, zero_text, joint_sem, cname, ds, rpos, rquat,
                                           clabel, obs_f, body_mask(obs_f), gbounds, None,
                                           mlabel, ts_val, seed, args.steps, save_npz_path=sp,
                                           also_r5=(mlabel == "T4_pchip_t075")))
            out_p.write_text(json.dumps(res, indent=2))
            print(f"  done {cname} (total keys={len(res)})", flush=True)
        print(f"Saved {out_p}")

    elif args.phase == "d2":
        out_p = out_dir / "stage4_d2_real60.json"
        res = load_or_create(out_p)
        print(f"=== Stage 4 D2 REAL Simple_Test win60 (M5 proxy, 6 clips, seeds 42,43, frozen t_start={args.t_start}) ===")
        for cname in D2_CLIPS:
            ds, rpos, rquat = load_clip(cname)
            for seed in (42, 43):
                for clabel, obs_f, om, gb, mlist in [
                    ("Dense", list(range(60)), np.ones((60, 52), bool), None, [("T2_dense", 0.0)]),
                    ("K3_9", kf9, body_mask(kf9), None, [("T3_sparse", 0.0), (f"T4_pchip_t{int(round(args.t_start*100)):03d}", args.t_start)]),
                ]:
                    for mlabel, ts_val in mlist:
                        key = f"{cname}|{clabel}|{mlabel}|s{seed}"
                        if key in res:
                            continue
                        sp = save_root / f"d2/{cname}_{clabel}_{mlabel}_s{seed}.npz" if seed == 42 else None
                        res.update(run_one(model, ca, rig, zero_text, joint_sem, cname, ds, rpos, rquat,
                                           clabel, obs_f, om, gb, None,
                                           mlabel, ts_val, seed, args.steps, save_npz_path=sp,
                                           lock_vel=(clabel == "Dense"), also_r5=(clabel == "K3_9" and ts_val > 0)))
            out_p.write_text(json.dumps(res, indent=2))
            print(f"  done {cname}", flush=True)
        print(f"Saved {out_p}")

    elif args.phase == "limb":
        out_p = out_dir / "stage4_limb_gaps.json"
        res = load_or_create(out_p)
        clips = ["S03_left_arm_raise", "S06_right_leg_knee", "N01_walk", "N06_arm_swing_step", "N07_run", "N12_punch_kick"]
        print(f"=== Stage 4 Single-Limb Gaps (6 clips, seeds 42,43, frozen t_start={args.t_start}) ===")
        for cname in clips:
            ds, rpos, rquat = load_clip(cname)
            for limb_name, jlist in [("left_arm", l_arm_idx), ("right_leg", r_leg_idx)]:
                for clabel, obs_f, lo, hi in [("G2_20", obs20, lo20, hi20), ("G3_30", obs30, lo30, hi30)]:
                    om = limb_mask(lo, hi, jlist)
                    for mlabel, ts_val in [(f"T3_{limb_name}_gap", 0.0), (f"T4_pchip_{limb_name}_t{int(round(args.t_start*100)):03d}", args.t_start)]:
                        for seed in (42, 43):
                            key = f"{cname}|{clabel}|{limb_name}|{mlabel}|s{seed}"
                            if key in res:
                                continue
                            out_sub = run_one(model, ca, rig, zero_text, joint_sem, cname, ds, rpos, rquat,
                                              f"{clabel}|{limb_name}", obs_f, om, (lo, hi), jlist,
                                              mlabel, ts_val, seed, args.steps, also_r5=(ts_val > 0))
                            res.update(out_sub)
            out_p.write_text(json.dumps(res, indent=2))
            print(f"  done {cname} (total keys={len(res)})", flush=True)
        print(f"Saved {out_p}")

    elif args.phase == "test":
        out_p = out_dir / "stage4_test.json"
        res = load_or_create(out_p)
        print(f"=== Stage 4 HELD-OUT TEST (D3_test N07-N12, seeds 42-45, frozen t_start={args.t_start}) ===")
        t_tag = f"t{int(round(args.t_start * 100)):03d}"
        for cname in D3_TEST:
            ds, rpos, rquat = load_clip(cname)
            for clabel, obs_f, gb in [("K3_9", kf9, None), ("G2_20", obs20, (lo20, hi20)), ("G3_30", obs30, (lo30, hi30)), ("G4_45", obs45, (lo45, hi45))]:
                for mlabel, ts_val in [("T3_pure_noise", 0.0), (f"T4_pchip_{t_tag}", args.t_start)]:
                    for seed in (42, 43, 44, 45):
                        key = f"{cname}|{clabel}|{mlabel}|s{seed}"
                        if key in res:
                            continue
                        sp = save_root / f"test/{cname}_{clabel}_{mlabel}_s{seed}.npz" if seed == 42 else None
                        res.update(run_one(model, ca, rig, zero_text, joint_sem, cname, ds, rpos, rquat,
                                           clabel, obs_f, body_mask(obs_f), gb, None,
                                           mlabel, ts_val, seed, args.steps, save_npz_path=sp,
                                           also_r5=(ts_val > 0)))
            out_p.write_text(json.dumps(res, indent=2))
            print(f"  done {cname} (total keys={len(res)})", flush=True)
        print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
