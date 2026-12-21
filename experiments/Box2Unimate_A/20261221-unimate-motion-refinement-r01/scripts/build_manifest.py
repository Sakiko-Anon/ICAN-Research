#!/usr/bin/env python3
"""Build ARTIFACT_MANIFEST.csv and manifest.json for 20261221-unimate-motion-refinement-r01."""
import csv
import hashlib
import json
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01")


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
        w.writeheader(); w.writerows(rows)
    total_mb = round(sum(r["size_bytes"] for r in rows) / (1024 ** 2), 2)
    ext_counts = {}
    for r in rows:
        ext_counts[r["ext"]] = ext_counts.get(r["ext"], 0) + 1
    man = {
        "run_id": "20261221-unimate-motion-refinement-r01",
        "experiment_id": "20261221-unimate-motion-refinement-r01",
        "module": "Box2Unimate_A",
        "date": "2026-12-21",
        "status": "运行完成",
        "primary_preview": "comparisons/plots/exp3_test_heldout_comparison.png",
        "file_count": len(rows),
        "total_size_mb": total_mb,
        "by_ext": ext_counts,
        "manifest_csv": "ARTIFACT_MANIFEST.csv",
    }
    (EXP / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Manifest] {len(rows)} files, {total_mb} MB -> {csv_p}")


if __name__ == "__main__":
    main()
