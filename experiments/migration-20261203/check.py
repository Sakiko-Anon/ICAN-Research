"""Workspace acceptance checks; invoke from any directory with Python 3.9+."""
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
import sys
from urllib.parse import unquote

root = Path(__file__).resolve().parents[2]
migration = Path(__file__).resolve().parent
projects = ("unimate", "dancingbox")
runs = json.loads((root / "experiments/runs.json").read_text(encoding="utf-8-sig"))["runs"]
refs = [root / ref["path"] for run in runs for ref in run["refs"]]
for path in refs:
    if path.is_file():
        with path.open("rb") as stream:
            assert stream.read(1), path
    else:
        assert path.is_dir(), path
print("history:", len(runs), "runs,", len(refs), "readable references")
docs = ["README.md", "experiments/README.md", "experiments/RUN_TEMPLATE.md"]
for project in projects:
    docs.extend([f"{project}/EXPERIMENTS.md", f"experiments/{project}/README.md", f"experiments/{project}/_template/README.md"])
total = 0
for name in docs:
    doc = root / name
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', doc.read_text(encoding="utf-8-sig")):
        if "://" in link or link.startswith("#"):
            continue
        assert (doc.parent / unquote(link.split("#")[0])).exists(), (name, link)
        total += 1
print("navigation:", total, "local links in", len(docs), "documents")
with (migration / "moves.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        assert not Path(row["old"]).exists()
        assert hashlib.sha256(Path(row["new"]).read_bytes()).hexdigest().upper() == row["sha256"]
print("all moved scripts match baseline SHA-256")
for project in projects:
    script = root / "experiments/replay.py"
    name = "20991231-audit-local-r01"
    target = script.parent / project / name
    for run_id, expected in [(name, 0), ("../../dancingbox/results", 2)]:
        rc = subprocess.run([sys.executable, "-B", str(script), project, run_id], capture_output=True)
        assert rc.returncode == expected, rc.stderr
        print(project, run_id, "exit", rc.returncode)
    assert not target.exists()
    # Synthetic pre-existing run; create exclusively, remove only this empty directory.
    target.mkdir()
    try:
        rc = subprocess.run([sys.executable, "-B", str(script), project, name], capture_output=True)
        assert rc.returncode == 2 and b"already exists" in rc.stderr, rc.stderr
        print(project, "duplicate exit", rc.returncode)
    finally:
        target.rmdir()