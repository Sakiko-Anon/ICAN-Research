import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
GROUPS = ["primary", "simple_head_tap"]
SUFFIX = "_".join(GROUPS)
metrics = []
sources = {}
rows = []
for group in GROUPS:
    metrics.append(json.loads((OUT / f"metrics_{group}.json").read_text()))
    sources.update(json.loads((OUT / f"sources_{group}.json").read_text()))
    with (OUT / f"per_frame_metrics_{group}.csv").open(newline="") as f:
        rows.extend(csv.DictReader(f))
result = dict(metrics[0])
result["results"] = {}
for item in metrics:
    result["results"].update(item["results"])
for path in (
    OUT / f"metrics_{SUFFIX}.json",
    OUT / f"sources_{SUFFIX}.json",
    OUT / f"per_frame_metrics_{SUFFIX}.csv",
):
    if path.exists():
        raise FileExistsError(path)
(OUT / f"metrics_{SUFFIX}.json").write_text(json.dumps(result, indent=2))
(OUT / f"sources_{SUFFIX}.json").write_text(json.dumps(sources, indent=2))
with (OUT / f"per_frame_metrics_{SUFFIX}.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("COMBINED", len(result["results"]), "clips and", len(rows), "frame rows")
