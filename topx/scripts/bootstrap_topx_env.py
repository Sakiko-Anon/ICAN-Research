import importlib.metadata as md
import os
import shutil
from pathlib import Path

SRC = Path("/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages")
DST = Path("/home/felix/miniconda3/envs/topx/lib/python3.10/site-packages")
ROOTS = ["torch", "numpy", "scipy", "pillow"]

assert SRC.is_dir() and DST.is_dir()

# Map normalized distribution name -> Distribution from SRC
dists = {}
for d in md.distributions(path=[str(SRC)]):
    name = (d.metadata.get("Name") or "").lower().replace("_", "-").replace(".", "-")
    dists[name] = d

def norm(s):
    return s.split(";")[0].split("[")[0].split("<")[0].split(">")[0].split("=")[0].split("!")[0].split("~")[0].strip().lower().replace("_", "-").replace(".", "-")

# BFS required packages (ignore extras)
selected = set()
queue = [norm(r) for r in ROOTS]
while queue:
    name = queue.pop(0)
    if name in selected or name not in dists:
        continue
    selected.add(name)
    d = dists[name]
    for req in d.requires or []:
        if "extra ==" in req or "extra==" in req:
            continue
        dep = norm(req)
        if dep and dep not in selected and dep in dists:
            queue.append(dep)

print(f"Copying {len(selected)} packages into isolated topx env:")
copied_files = 0
for name in sorted(selected):
    d = dists[name]
    print(f"  - {d.metadata['Name']}=={d.version}")
    files = d.files or []
    for f in files:
        if ".." in f.parts or str(f).startswith("/"):
            continue
        sp = SRC / f
        dp = DST / f
        if sp.is_file() or sp.is_symlink():
            dp.parent.mkdir(parents=True, exist_ok=True)
            if not dp.exists():
                shutil.copy2(sp, dp)
                copied_files += 1
print(f"Done. Copied {copied_files} files cleanly.")
