#!/usr/bin/env python3
"""Quick diagnostic: why did B2_pchip spike on D3_natural_test K1_30?"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")
d = json.loads((EXP / "metrics/exp1_cpu_baselines.json").read_text(encoding="utf-8"))
for cid, v in d.items():
    if v["dataset"].startswith("D3_"):
        s = v["runs"]["K1_30|B1_slerp"]["nkf_fk_all_rel_bu"]
        p = v["runs"]["K1_30|B2_pchip"]["nkf_fk_all_rel_bu"]
        flag = " <-- SPIKE!" if p > s * 2.0 else ""
        print(f"{cid:20s} [{v['dataset']:15s}] K1_30 slerp={s:.4f} pchip={p:.4f}{flag}")

# Check max rotation magnitude & angle jumps on N07..N12
for cid in ["N07_run", "N08_walk_turn", "N09_squat_hold", "N10_jump_forward", "N11_wave_left", "N12_punch_kick"]:
    z = np.load(EXP / "inputs/natural_motion" / f"{cid}.npz")
    q = z["local_rotations"][:60]
    names = [str(x) for x in z["joint_names"].tolist()]
    worst = (0.0, "")
    for j in range(52):
        qq = q[:, j, [1, 2, 3, 0]].copy()
        for t in range(1, len(qq)):
            if np.dot(qq[t], qq[t-1]) < 0:
                qq[t] = -qq[t]
        rv = Rotation.from_quat(qq).as_rotvec()
        jmp = float(np.max(np.linalg.norm(np.diff(rv, axis=0), axis=-1)))
        if jmp > worst[0]:
            worst = (jmp, names[j])
    print(f"  rotvec max step {cid:20s}: {np.degrees(worst[0]):6.1f} deg at {worst[1]}")
