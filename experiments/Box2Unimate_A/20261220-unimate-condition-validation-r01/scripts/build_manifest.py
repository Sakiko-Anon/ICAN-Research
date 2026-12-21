#!/usr/bin/env python3
"""Build ARTIFACT_MANIFEST.csv and manifest.json for 20261220-unimate-condition-validation-r01."""
import csv
import hashlib
import json
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    rows = []
    for p in sorted(EXP.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(EXP).as_posix()
        if rel in ("ARTIFACT_MANIFEST.csv", "manifest.json"):
            continue
        st = p.stat()
        rows.append({
            "path": rel,
            "size_bytes": st.st_size,
            "ext": p.suffix.lower(),
            "sha256": sha256_file(p) if st.st_size <= 50 * 1024 * 1024 else "skipped_gt_50mb",
        })

    csv_p = EXP / "ARTIFACT_MANIFEST.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size_bytes", "ext", "sha256"])
        w.writeheader()
        w.writerows(rows)

    total_bytes = sum(r["size_bytes"] for r in rows)
    ext_counts = {}
    for r in rows:
        ext_counts[r["ext"]] = ext_counts.get(r["ext"], 0) + 1

    man = {
        "experiment_id": "20261220-unimate-condition-validation-r01",
        "file_count": len(rows),
        "total_size_mb": round(total_bytes / (1024 ** 2), 2),
        "by_ext": ext_counts,
        "manifest_csv": "ARTIFACT_MANIFEST.csv",
    }
    (EXP / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"[Manifest] {len(rows)} files, {man['total_size_mb']} MB -> {csv_p}")


if __name__ == "__main__":
    main()
