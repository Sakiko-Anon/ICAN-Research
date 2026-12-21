#!/usr/bin/env python3
"""Phase A (CPU baselines): Run zero-leakage SLERP & PCHIP across ALL 26 clips
(D1: 8 synthetic GT, D2: 6 real win60 M5 proxy, D3: 12 independent DancingBox HumanML3D clips)
for:
  - Exp 1: Keyframe density K1=30, K2=15, K3=9 (stride-8), K4=4, K5=2
  - Exp 2: Continuous missing motion G1=10, G2=20, G3=30, G4=45
           (a) full-body temporal gap
           (b) left_arm single-limb gap
           (c) right_leg single-limb gap

Also copies lightweight manifest pointers into inputs/synthetic/ and inputs/mocap_reference/.
"""
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
PREV = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01")
sys.path.insert(0, str(EXP / "scripts"))

from common_refinement import (
    LEFT_ARM_CHAIN,
    RIGHT_LEG_CHAIN,
    eval_refinement_metrics,
    interp_pose_sequence,
    make_gap_observed_indices,
    make_keyframe_indices,
)

K_SPECS = [("K1_30", 30), ("K2_15", 15), ("K3_9", 9), ("K4_4", 4), ("K5_2", 2)]
G_SPECS = [("G1_10", 10), ("G2_20", 20), ("G3_30", 30), ("G4_45", 45)]


def load_all_26_clips():
    clips = []
    # D1: 8 synthetic digital GT
    syn_m = json.loads((PREV / "inputs/synthetic/manifest.json").read_text(encoding="utf-8"))
    (EXP / "inputs/synthetic/manifest.json").write_text(json.dumps({
        "source_experiment": str(PREV),
        "count": len(syn_m),
        "clips": syn_m,
    }, indent=2), encoding="utf-8")
    for sid, info in syn_m.items():
        z = np.load(PREV / "features/encoded" / f"{sid}.npz")
        clips.append({
            "id": sid, "dataset": "D1_synthetic", "split": "eval",
            "category": info["limb"], "prompt": info["prompt"],
            "gpos": z["gt_global_positions"][:60].astype(np.float64),
            "lrot": z["gt_local_rotations"][:60].astype(np.float64),
            "names": [str(x) for x in z["joint_names"].tolist()],
            "parents": z["parents"].astype(np.int32),
            "offsets": z["tpos_offsets"].astype(np.float64),
        })

    # D2: 6 real win60 M5 proxy
    real_m = json.loads((PREV / "inputs/mocap_reference/manifest.json").read_text(encoding="utf-8"))
    (EXP / "inputs/mocap_reference/manifest.json").write_text(json.dumps({
        "source_experiment": str(PREV),
        "note": "Real videos evaluated against M5 Direct IK proxy (NOT optical MoCap GT).",
        "count": len(real_m),
        "clips": real_m,
    }, indent=2), encoding="utf-8")
    for vn, info in real_m.items():
        m5 = np.load(info["M5_win60_motion_npz"])
        clips.append({
            "id": vn, "dataset": "D2_real_m5ref", "split": "eval",
            "category": info["primary_limb"], "prompt": info["prompt"],
            "gpos": m5["global_positions"][:60].astype(np.float64),
            "lrot": m5["local_rotations"][:60].astype(np.float64),
            "names": [str(x) for x in m5["joint_names"].tolist()],
            "parents": m5["parents"].astype(np.int32),
            "offsets": m5["tpos_offsets"].astype(np.float64),
        })

    # D3: 12 independent natural motions (6 dev, 6 test)
    d3_m = json.loads((EXP / "inputs/natural_motion/manifest.json").read_text(encoding="utf-8"))
    for cid, info in d3_m.items():
        z = np.load(EXP / "inputs/natural_motion" / f"{cid}.npz")
        clips.append({
            "id": cid, "dataset": f"D3_natural_{info['split']}", "split": info["split"],
            "category": info["category"], "prompt": info["prompt"],
            "gpos": z["global_positions"][:60].astype(np.float64),
            "lrot": z["local_rotations"][:60].astype(np.float64),
            "names": [str(x) for x in z["joint_names"].tolist()],
            "parents": z["parents"].astype(np.int32),
            "offsets": z["tpos_offsets"].astype(np.float64),
        })
    return clips


def main():
    clips = load_all_26_clips()
    print(f"[Phase A CPU] Loaded {len(clips)} clips (D1:8, D2:6, D3-dev:6, D3-test:6)")

    # Exp 1: Keyframe density
    kf_res = {}
    for cl in clips:
        cid = cl["id"]
        kf_res[cid] = {"dataset": cl["dataset"], "category": cl["category"], "runs": {}}
        for ktag, kc in K_SPECS:
            obs = make_keyframe_indices(kc, 60)
            for meth, mtag in (("slerp", "B1_slerp"), ("pchip", "B2_pchip")):
                p_o, q_o = interp_pose_sequence(cl["lrot"], cl["gpos"][:, 0], obs, meth, cl["offsets"], cl["parents"])
                m = eval_refinement_metrics(p_o, q_o, cl["gpos"], cl["lrot"], cl["parents"], cl["names"], obs)
                kf_res[cid]["runs"][f"{ktag}|{mtag}"] = m
    (EXP / "metrics/exp1_cpu_baselines.json").write_text(json.dumps(kf_res, indent=2), encoding="utf-8")

    # Exp 2: Continuous missing motion (full_body, left_arm, right_leg)
    gap_res = {}
    for cl in clips:
        cid = cl["id"]
        names = cl["names"]
        larm = [names.index(f"mixamorig:{n}") for n in LEFT_ARM_CHAIN]
        rleg = [names.index(f"mixamorig:{n}") for n in RIGHT_LEG_CHAIN]
        gap_res[cid] = {"dataset": cl["dataset"], "category": cl["category"], "runs": {}}
        for gtag, gl in G_SPECS:
            obs, glo, ghi = make_gap_observed_indices(gl, 60)
            for scope, tjs in (("full_body", None), ("left_arm", larm), ("right_leg", rleg)):
                for meth, mtag in (("slerp", "B1_slerp"), ("pchip", "B2_pchip")):
                    p_o, q_o = interp_pose_sequence(cl["lrot"], cl["gpos"][:, 0], obs, meth, cl["offsets"], cl["parents"], target_joints=tjs)
                    m = eval_refinement_metrics(
                        p_o, q_o, cl["gpos"], cl["lrot"], cl["parents"], names, obs,
                        gap_bounds=(glo, ghi), active_joints=tjs,
                    )
                    gap_res[cid]["runs"][f"{gtag}|{scope}|{mtag}"] = m
    (EXP / "metrics/exp2_cpu_baselines.json").write_text(json.dumps(gap_res, indent=2), encoding="utf-8")

    # Print crisp tables!
    print("\n=== EXP 1: KEYFRAME DENSITY — NON-KEYFRAME FK RMS (mean, BU) ===")
    print(f"{'Dataset':18s} {'Method':9s} " + " ".join(f"{t:>7s}" for t, _ in K_SPECS))
    for ds in ("D1_synthetic", "D2_real_m5ref", "D3_natural_dev", "D3_natural_test"):
        for mtag in ("B1_slerp", "B2_pchip"):
            vals = []
            for ktag, _ in K_SPECS:
                arr = [v["runs"][f"{ktag}|{mtag}"]["nkf_fk_all_rel_bu"] for v in kf_res.values() if v["dataset"] == ds]
                vals.append(f"{np.mean(arr):7.4f}")
            print(f"{ds:18s} {mtag:9s} " + " ".join(vals))

    print("\n=== EXP 2: CONTINUOUS GAP (FULL BODY) — GAP FK RMS (mean, BU) ===")
    print(f"{'Dataset':18s} {'Method':9s} " + " ".join(f"{t:>7s}" for t, _ in G_SPECS))
    for ds in ("D1_synthetic", "D2_real_m5ref", "D3_natural_dev", "D3_natural_test"):
        for mtag in ("B1_slerp", "B2_pchip"):
            vals = []
            for gtag, _ in G_SPECS:
                arr = [v["runs"][f"{gtag}|full_body|{mtag}"]["nkf_fk_all_rel_bu"] for v in gap_res.values() if v["dataset"] == ds]
                vals.append(f"{np.mean(arr):7.4f}")
            print(f"{ds:18s} {mtag:9s} " + " ".join(vals))

    print("\n=== EXP 2: CONTINUOUS GAP (D3_natural_test, HARDEST) — BY SCOPE (G3=30f, G4=45f) ===")
    for scope in ("full_body", "left_arm", "right_leg"):
        for mtag in ("B1_slerp", "B2_pchip"):
            g3 = np.mean([v["runs"][f"G3_30|{scope}|{mtag}"]["nkf_fk_all_rel_bu"] for v in gap_res.values() if v["dataset"] == "D3_natural_test"])
            g4 = np.mean([v["runs"][f"G4_45|{scope}|{mtag}"]["nkf_fk_all_rel_bu"] for v in gap_res.values() if v["dataset"] == "D3_natural_test"])
            r4 = np.mean([v["runs"][f"G4_45|{scope}|{mtag}"]["nkf_rot_mean_deg"] for v in gap_res.values() if v["dataset"] == "D3_natural_test"])
            print(f"  {scope:10s} {mtag:9s}  G3_30={g3:.4f} BU  G4_45={g4:.4f} BU (rot={r4:.1f} deg)")

    print("\n=== TOP 6 HARDEST D3 CLIPS AT G4=45f FULL BODY (PCHIP fails dramatically!) ===")
    hard = sorted(
        [(cid, v["runs"]["G4_45|full_body|B2_pchip"]["nkf_fk_all_rel_bu"], v["runs"]["G4_45|full_body|B2_pchip"]["nkf_rot_mean_deg"])
         for cid, v in gap_res.items() if v["dataset"].startswith("D3_")],
        key=lambda x: -x[1],
    )
    for cid, e, r in hard[:8]:
        print(f"  {cid:20s}: G4_45 PCHIP nkf_fk={e:.4f} BU, rot={r:.1f} deg")


if __name__ == "__main__":
    main()
