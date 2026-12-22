"""Generate ARTIFACT_MANIFEST.csv and manifest.json for 20261222-topx-semantic-encoding-llama3-r01."""
import csv
import json
from collections import Counter
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01")
rows = []
by_ext = Counter()
for p in sorted(EXP.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(EXP).as_posix()
    if rel in ("ARTIFACT_MANIFEST.csv", "manifest.json") or "__pycache__" in p.parts:
        continue
    ext = p.suffix.lower() or "<none>"
    by_ext[ext] += 1
    rows.append([rel, p.stat().st_size, ext])

with (EXP / "ARTIFACT_MANIFEST.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["relative_path", "size_bytes", "ext"])
    w.writerows(rows)

tot_mb = round(sum(r[1] for r in rows) / (1024 * 1024), 2)
manifest = {
    "run_id": "20261222-topx-semantic-encoding-llama3-r01",
    "experiment_id": "20261222-topx-semantic-encoding-llama3-r01",
    "module": "Box2TopX",
    "date": "2026-12-22",
    "backbone": "LLM2Vec-Meta-Llama-3-8B-Instruct",
    "status": "运行完成",
    "primary_preview": "comparisons/plots/embedding_alignment_llama3_vs_official.png",
    "file_count": len(rows),
    "total_size_mb": tot_mb,
    "by_ext": dict(sorted(by_ext.items())),
    "manifest_csv": "ARTIFACT_MANIFEST.csv",
}
(EXP / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
print(f"Wrote ARTIFACT_MANIFEST.csv & manifest.json: {len(rows)} files, {tot_mb} MB")
