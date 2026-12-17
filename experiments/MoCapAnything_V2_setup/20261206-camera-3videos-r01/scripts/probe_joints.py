import json
from pathlib import Path
p = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01/intermediate/m2/skeleton_mapping.json")
d = json.loads(p.read_text(encoding="utf-8"))
names = d.get("joint_names") or []
print("n_joints", len(names))
print("joint_names", names)
