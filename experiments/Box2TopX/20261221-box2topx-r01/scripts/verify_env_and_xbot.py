import json
from pathlib import Path
import numpy as np
import torch, scipy, PIL

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} numpy={np.__version__} scipy={scipy.__version__} pillow={PIL.__version__}")
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
    a = torch.randn(256, 256, device="cuda")
    b = a @ a.T
    print("cuda matmul ok, max:", float(b.abs().max()))

ROOT = Path("/mnt/d/Projects/SSH/ican")
meta = json.loads((ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/intermediate/rig52_meta.json").read_text())
z = np.load(ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded/S01_tpose_idle.npz", allow_pickle=True)
P0 = z["gt_global_positions"][0]
names = [str(n) for n in z["joint_names"]]
parents = z["parents"].astype(np.int32)
tpos_offsets = z["tpos_offsets"].astype(np.float64)

print("\n=== X-Bot 52 Coordinate Check (S01 T-pose frame 0) ===")
print("min XYZ:", P0.min(0), "max XYZ:", P0.max(0))
print("extent:", P0.max(0) - P0.min(0), "s_rig:", float(np.linalg.norm(P0.max(0) - P0.min(0))))
for target in ("mixamorig:Hips", "mixamorig:Head", "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftHand",
               "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightHand",
               "mixamorig:LeftUpLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
               "mixamorig:RightUpLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase"):
    i = names.index(target)
    print(f"  {i:2d} {target:25s}: P0={np.round(P0[i], 4)} off={np.round(tpos_offsets[i], 4)} parent={parents[i]}")

# Verify FK from tpos_offsets matches P0
P_fk = np.zeros_like(P0)
P_fk[0] = P0[0]
for j in range(1, len(names)):
    P_fk[j] = P_fk[parents[j]] + tpos_offsets[j]
print("Max |FK(identity, tpos_offsets) - P0|:", float(np.abs(P_fk - P0).max()))

# Check parent-before-child ordering
assert parents[0] == -1 and all(0 <= parents[j] < j for j in range(1, len(parents))), "parent-before-child violated"
print("parent-before-child: OK")

# Check side convention (TopX requires +Y up, +Z forward, +X left)
l_arm = P0[names.index("mixamorig:LeftArm")]
r_arm = P0[names.index("mixamorig:RightArm")]
l_toe = P0[names.index("mixamorig:LeftToeBase")] - P0[names.index("mixamorig:LeftFoot")]
print(f"LeftArm.x={l_arm[0]:.4f}, RightArm.x={r_arm[0]:.4f}, (LeftToe - LeftFoot)={np.round(l_toe, 4)}")
print("TopX expectation: +X = left, +Y = up, +Z = forward (toe - foot has +Z)")
