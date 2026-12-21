import json
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")

print("=== rig52_meta.json ===")
meta = json.loads((ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/intermediate/rig52_meta.json").read_text())
print("keys:", list(meta.keys()))
for k in ("names", "joint_names", "parents", "tpos_offsets", "offsets", "rest_local"):
    if k in meta:
        v = meta[k]
        print(f"  {k}: len={len(v)} sample={v[:3]}")

print("\n=== S01_tpose_idle.npz ===")
z = np.load(ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded/S01_tpose_idle.npz", allow_pickle=True)
for k in z.files:
    print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}")

print("\n=== N01_walk.npz ===")
z = np.load(ROOT / "experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/inputs/natural_motion/N01_walk.npz", allow_pickle=True)
for k in z.files:
    print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}")

print("\n=== D2 Simple_Test M5_direct_ik lengths ===")
anim_dir = ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/animations"
for vd in sorted(anim_dir.iterdir()):
    if not vd.is_dir():
        continue
    m5 = vd / "M5_direct_ik/motion.npz"
    m5w = vd / "M5_direct_ik_win60/motion.npz"
    m2 = vd / "M2_box2unimate_dense/motion.npz"
    m3 = vd / "M3_box2unimate_sparse/motion.npz"
    info = []
    for lbl, p in [("full", m5), ("win60", m5w), ("M2", m2), ("M3", m3)]:
        if p.exists():
            zf = np.load(p, allow_pickle=True)
            k0 = "global_pos" if "global_pos" in zf.files else zf.files[0]
            info.append(f"{lbl}={zf[k0].shape[0]}f")
        else:
            info.append(f"{lbl}=MISSING")
    print(f"  {vd.name}: " + ", ".join(info))
if (anim_dir / "standing-idle/M5_direct_ik/motion.npz").exists():
    zf = np.load(anim_dir / "standing-idle/M5_direct_ik/motion.npz", allow_pickle=True)
    print("  M5 keys:", [(k, zf[k].shape, str(zf[k].dtype)) for k in zf.files])

print("\n=== demo/viking_worker/skeleton.npz ===")
zw = np.load(ROOT / "topx/TopX-OOD-Code/demo/viking_worker/skeleton.npz", allow_pickle=False)
print("  files:", zw.files)
print("  J:", len(zw["joint_names"]), "s_rig:", zw["s_rig"])
print("  joint_names:", [str(x) for x in zw["joint_names"]])
print("  P_rest_global[0]:", zw["P_rest_global"][0], "min_y:", zw["P_rest_global"][:, 1].min(), "max_y:", zw["P_rest_global"][:, 1].max())
if "joint_descriptions" in zw.files:
    print("  joint_descriptions[:10]:", [str(x) for x in zw["joint_descriptions"][:10]])

print("\n=== demo/crawling_human/skeleton.npz ===")
zc = np.load(ROOT / "topx/TopX-OOD-Code/demo/crawling_human/skeleton.npz", allow_pickle=False)
print("  J:", len(zc["joint_names"]), "s_rig:", zc["s_rig"])
print("  joint_names:", [str(x) for x in zc["joint_names"]])
