#!/usr/bin/env python3
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

out_dir = Path("/mnt/d/Projects/SSH/ican/topx/models")
out_dir.mkdir(parents=True, exist_ok=True)
p = hf_hub_download(repo_id="Tevior/TopX-OOD", filename="topx.pt", local_dir=str(out_dir))
print("Downloaded:", p)
h = hashlib.sha256()
with open(p, "rb") as f:
    for blk in iter(lambda: f.read(1 << 24), b""):
        h.update(blk)
print("Size bytes:", Path(p).stat().st_size)
print("SHA256:", h.hexdigest())
