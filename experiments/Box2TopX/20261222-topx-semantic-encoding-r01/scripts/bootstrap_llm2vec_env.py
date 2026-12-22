import importlib.metadata as md
import shutil
from pathlib import Path

SRC = Path("/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages")
DST = Path("/home/felix/miniconda3/envs/llm2vec/lib/python3.10/site-packages")
ROOTS = ["torch", "numpy", "scipy", "pillow"]

dists = {}
for d in md.distributions(path=[str(SRC)]):
    name = (d.metadata.get("Name") or "").lower().replace("_", "-").replace(".", "-")
    dists[name] = d

def norm(s):
    return s.split(";")[0].split("[")[0].split("<")[0].split(">")[0].split("=")[0].split("!")[0].split("~")[0].strip().lower().replace("_", "-").replace(".", "-")

selected, queue = set(), [norm(r) for r in ROOTS]
while queue:
    name = queue.pop(0)
    if name in selected or name not in dists:
        continue
    selected.add(name)
    for req in dists[name].requires or []:
        if "extra ==" in req or "extra==" in req:
            continue
        dep = norm(req)
        if dep and dep not in selected and dep in dists:
            queue.append(dep)

copied = 0
for name in sorted(selected):
    d = dists[name]
    for f in d.files or []:
        if ".." in f.parts or str(f).startswith("/"):
            continue
        sp, dp = SRC / f, DST / f
        if sp.is_file() or sp.is_symlink():
            dp.parent.mkdir(parents=True, exist_ok=True)
            if not dp.exists():
                shutil.copy2(sp, dp)
                copied += 1
print(f"Bootstrapped {len(selected)} packages ({copied} files) into isolated llm2vec env.")
