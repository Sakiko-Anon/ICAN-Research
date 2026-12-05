import argparse
from pathlib import Path
import json
import re

archive = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description="Stage an isolated Motion Expansion retry; never runs inference.")
parser.add_argument("run_id", help="e.g. 20261204-motion-expansion-5060-r02")
parser.add_argument("--prepare", action="store_true", help="write input recipes to the new run")
args = parser.parse_args()
if not re.fullmatch(r"[0-9]{8}-motion-expansion-5060-r(?:0[2-9]|[1-9][0-9])", args.run_id):
    parser.error("Use YYYYMMDD-motion-expansion-5060-r02 or higher")
target = archive.parent / args.run_id
if target.exists() or target.is_symlink():
    parser.error(f"New run already exists: {target}")
base = "/mnt/d/Projects/SSH/ican/experiments/unimate/"
old = base + archive.name
new = base + target.name
files = {}
for folder, suffixes in (("scripts", {".sh", ".py"}), ("cases", {".json"})):
    for src in sorted((archive / folder).iterdir()):
        if not src.is_file() or src.suffix not in suffixes or src.name == Path(__file__).name:
            continue
        content = src.read_text(encoding="utf-8-sig").replace(old, new)
        if old in content:
            raise ValueError(f"Unexpected archived path in {src.name}")
        files[f"{folder}/{src.name}"] = content
files["COMMANDS.md"] = (archive / "COMMANDS.md").read_text(encoding="utf-8-sig").replace(old, new).replace(archive.name, target.name)
assert f"export RUN={new}" in files["scripts/env.sh"]
assert all(old not in x for x in files.values())
print(json.dumps({"source": str(archive), "new_run": str(target), "creates": sorted(files), "executes_gpu": False}, indent=2))
if args.prepare:
    target.mkdir()
    for sub in ("scripts", "cases", "inputs", "logs", "outputs"):
        (target / sub).mkdir()
    for rel, content in files.items():
        with (target / rel).open("x", encoding="utf-8", newline="\n") as out:
            out.write(content)
    meta = json.loads((archive / "run.json").read_text(encoding="utf-8-sig"))
    meta["run_id"] = args.run_id
    meta["comparison_to"] = archive.name
    # Carry only the intended configuration; old measurements and evidence are not new results.
    for key in ("case_results", "archive", "representatives"):
        meta.pop(key, None)
    meta["outputs"] = []
    meta["execution"] = {"environment": meta["execution"]["environment"], "checkpoint": meta["execution"]["checkpoint"], "code_revision": None, "exact_command_log": "logs/commands.txt"}
    meta["inputs"] = [
        dict(x, path=x["path"].replace(f"experiments/unimate/{archive.name}/cases/", f"experiments/unimate/{target.name}/cases/"),
             sha256_at_reference=x["sha256"])
        for x in meta["inputs"]
    ]
    (target / "inputs" / "sources.json").write_text(
        json.dumps({"path_base": "ican workspace root", "assets": meta["inputs"]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    meta["stages"] = [{"name": x["name"], "status": "not_run"} for x in meta["stages"]]
    meta["validation"] = {"technical": "not_run", "motion_quality": "not_reviewed", "notes": "Inputs and parameters staged from the archived run; no new runtime or result is claimed."}
    (target / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (target / "README.md").write_text("# Motion Expansion retry\n\nNo inference run yet. Inspect paths, then see [COMMANDS.md](COMMANDS.md).\n", encoding="utf-8")

