#!/usr/bin/env python3
"""Deep source & data audit for UniMate f60 (20261220-unimate-condition-validation-r01)."""
import inspect
import json
import sys
from pathlib import Path
import numpy as np

UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate")
sys.path.insert(0, str(UNI))

from Quaternions import Quaternions
from unimate.utils.rotation_conversions import rotation_6d_to_matrix_np

# 1. Inspect Quaternions.rotation_matrix(cont6d=True)
print("=== Quaternions file ===")
print(inspect.getfile(Quaternions))
print(inspect.getsource(Quaternions.rotation_matrix))

# 2. Verify cont6d round-trip (columns vs rows!)
rng = np.random.default_rng(0)
from scipy.spatial.transform import Rotation
R_true = Rotation.random(5, random_state=rng).as_matrix()
q_true = Quaternions(Rotation.from_matrix(R_true).as_quat()[:, [3, 0, 1, 2]])
c6 = q_true.rotation_matrix(cont6d=True)
R_rec = rotation_6d_to_matrix_np(c6)
print("=== 6D rotation round-trip max err ===")
print("R_true[0]:\n", np.round(R_true[0], 4))
print("c6[0]:", np.round(c6[0], 4))
print("max |R_rec - R_true|:", float(np.max(np.abs(R_rec - R_true))))

# 3. Inspect dataset_stats.npy
stats = np.load(UNI / "outputs/unimate_uniml3d_f60_v3/dataset_stats.npy", allow_pickle=True).item()
print("\n=== dataset_stats.npy keys ===", list(stats.keys()))
for k, v in stats.items():
    print(f"[{k}] mean_root  = {np.round(v['mean_root'], 4)}")
    print(f"[{k}] std_root   = {np.round(v['std_root'], 4)}")
    print(f"[{k}] mean_local = {np.round(v['mean_local'], 4)}")
    print(f"[{k}] std_local  = {np.round(v['std_local'], 4)}")

# 4. Inspect XBot52 cond.npy vs rig52_meta
rig = np.load("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/cond.npy", allow_pickle=True).item()["XBot52"]
print("\n=== XBot52 cond.npy keys ===", list(rig.keys()))
print("tpos_first_frame shape:", np.shape(rig["tpos_first_frame"]),
      "y min/max:", float(np.min(rig["tpos_first_frame"][:, 1])), float(np.max(rig["tpos_first_frame"][:, 1])))
print("Hips rest:", np.round(rig["tpos_first_frame"][0], 4))
print("LeftFoot/RightFoot rest:", np.round(rig["tpos_first_frame"][9], 4), np.round(rig["tpos_first_frame"][8], 4))
print("LeftToe/RightToe rest:", np.round(rig["tpos_first_frame"][14], 4), np.round(rig["tpos_first_frame"][13], 4))
print("tpos_offsets[0]:", np.round(rig["tpos_offsets"][0], 4))
