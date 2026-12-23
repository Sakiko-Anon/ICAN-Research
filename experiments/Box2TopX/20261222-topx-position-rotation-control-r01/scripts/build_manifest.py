#!/usr/bin/env python3
"""Build ARTIFACT_MANIFEST.csv and unified EXPERIMENT_MATRIX.csv."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-position-rotation-control-r01")


def sha256_short(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    # Unified EXPERIMENT_MATRIX.csv
    mrows = []
    for sp in ("synthetic", "dev", "test"):
        mp = EXP / f"runs/stage3_ablations/matrix_{sp}.csv"
        if mp.exists():
            with open(mp, encoding="utf-8") as f:
                mrows.extend(list(csv.DictReader(f)))
    db_csv = EXP / "metrics/stage5_dancingbox_results.csv"
    if db_csv.exists():
        with open(db_csv, encoding="utf-8") as f:
            seen = set()
            for r in csv.DictReader(f):
                k = (r["clip"], r["route"])
                if k not in seen:
                    seen.add(k)
                    mrows.append({"clip": r["clip"], "dataset": "dancingbox_real", "density": "win60",
                                  "cond_id": r["route"], "seeds": "42,43", "status": "DONE"})
    u_csv = EXP / "metrics/stage4_unimate_results.csv"
    if u_csv.exists():
        with open(u_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mrows.append({"clip": r["clip"], "dataset": f"unimate_{r['dataset']}", "density": r["density"],
                              "cond_id": r["cond_id"], "seeds": r["seed"], "status": r["status"]})
    if mrows:
        with open(EXP / "EXPERIMENT_MATRIX.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["clip", "dataset", "density", "cond_id", "seeds", "status"])
            w.writeheader()
            w.writerows(mrows)

    # ARTIFACT_MANIFEST.csv
    arows = []
    total_bytes = 0
    for p in sorted(EXP.rglob("*")):
        if not p.is_file() or p.name == "ARTIFACT_MANIFEST.csv" or "__pycache__" in p.parts:
            continue
        sz = p.stat().st_size
        total_bytes += sz
        rel = p.relative_to(EXP).as_posix()
        arows.append({
            "rel_path": rel,
            "size_bytes": sz,
            "sha256_16": sha256_short(p) if sz <= 50 * 1024 * 1024 else "SKIP_GT_50MB",
            "category": rel.split("/")[0] if "/" in rel else "doc",
        })
    with open(EXP / "ARTIFACT_MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "size_bytes", "sha256_16", "category"])
        w.writeheader()
        w.writerows(arows)

    manifest = {
        "experiment_id": "20261222-topx-position-rotation-control-r01",
        "file_count": len(arows),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "matrix_rows": len(mrows),
    }
    (EXP / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Manifest] {len(arows)} files / {manifest['total_mb']} MB | matrix_rows={len(mrows)}")


if __name__ == "__main__":
    main()
