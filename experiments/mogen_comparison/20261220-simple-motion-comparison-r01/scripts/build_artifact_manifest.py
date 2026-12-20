#!/usr/bin/env python3
"""Generate ARTIFACT_MANIFEST.csv with relative path, category, size_bytes, and sha256."""
import csv
import hashlib
from pathlib import Path

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
OUT = EXP / "ARTIFACT_MANIFEST.csv"

SKIP_PARTS = {"__pycache__", ".git"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    rows = []
    for p in sorted(EXP.rglob("*")):
        if not p.is_file() or p == OUT:
            continue
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        rel = p.relative_to(EXP).as_posix()
        cat = rel.split("/")[0] if "/" in rel else "root"
        size = p.stat().st_size
        # Hash all deliverables; skip hashing raw MAV2 >1MB per-frame .obj meshes to stay fast
        if "/camera/mesh/" in rel and rel.endswith(".obj"):
            digest = "SKIPPED_LARGE_RAW_OBJ"
        else:
            digest = sha256_file(p)
        rows.append({
            "relative_path": rel,
            "category": cat,
            "ext": p.suffix.lower(),
            "size_bytes": size,
            "sha256": digest,
        })
    with OUT.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["relative_path", "category", "ext", "size_bytes", "sha256"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"Wrote {OUT} with {len(rows)} artifacts.")


if __name__ == "__main__":
    main()
