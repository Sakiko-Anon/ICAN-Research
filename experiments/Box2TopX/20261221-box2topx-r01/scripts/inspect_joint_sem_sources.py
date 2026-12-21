import json
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
meta = json.loads((ROOT / "experiments/mogen_comparison/20261220-simple-motion-comparison-r01/intermediate/rig52_meta.json").read_text())
xbot_names = meta["joint_names"]
print("X-Bot 52 joints:")
for i, n in enumerate(xbot_names):
    print(f"  {i:2d}: {n:28s} parent={meta['parents'][i]:2d}")

print("\nDemo skeletons joint descriptions matching Left/Right Leg / Hand / Spine:")
for demo_name in ("crawling_human", "viking_worker", "wolf_lowpoly", "mech_striker", "stag"):
    p = ROOT / "topx/TopX-OOD-Code/demo" / demo_name / "skeleton.npz"
    if not p.exists():
        continue
    z = np.load(p, allow_pickle=False)
    print(f"\n--- {demo_name} (J={len(z['joint_names'])}) ---")
    for jn, jd in zip(z["joint_names"], z["joint_descriptions"]):
        if any(k in str(jd).lower() for k in ("thigh", "shin", "knee", "foot", "toe", "hip", "pelvis", "thumb", "index", "middle", "ring", "pinky", "head", "neck", "shoulder", "arm", "hand", "spine", "root")):
            print(f"  {str(jn):34s} -> {str(jd)}")
