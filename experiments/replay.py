"""Preflight a local smoke recipe or run it inside its WSL conda environment."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", choices=("unimate", "dancingbox"))
    cli.add_argument("run_id")
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    project = BASE / args.project
    if project.resolve() != project or not re.fullmatch(r"[0-9]{8}-[a-z0-9-]{1,64}-r[0-9]{2}", args.run_id):
        cli.error("Expected a local project and YYYYMMDD-task-device-rNN")
    run = project / args.run_id
    if os.path.lexists(run):
        cli.error("Run already exists: " + str(run))
    profile = json.loads((project / "smoke.json").read_text(encoding="utf-8-sig"))
    cwd = (BASE.parent / profile["source"]).resolve()
    for name in profile["required"]:
        path = (cwd / name).resolve()
        if not path.is_relative_to(BASE.parent) or not path.is_file():
            cli.error("Missing or external dependency: " + str(path))
        with path.open("rb") as stream:
            if not stream.read(1):
                cli.error("Empty dependency: " + str(path))
    output = run / "outputs" / "sample"
    command = [sys.executable, "-B", "-m", profile["module"], *profile["args"], "--output_dir", str(output)]
    plan = dict(project=args.project, run_id=args.run_id, cwd=str(cwd), argv=command, recipe=profile)
    record = json.dumps(plan, ensure_ascii=False, indent=2)
    print(record)
    if not args.execute:
        return 0
    if sys.platform != "linux" or os.getenv("CONDA_DEFAULT_ENV") != profile["environment"]:
        cli.error("Activate the specified local WSL conda environment first")
    run.mkdir()
    logs = run / "logs"
    logs.mkdir()
    output.parent.mkdir()
    (run / "run.json").write_text(record, encoding="utf-8")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    with (logs / "sample.log").open("xb") as log:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    (logs / "exit-code.txt").write_text(str(result.returncode), encoding="ascii")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())