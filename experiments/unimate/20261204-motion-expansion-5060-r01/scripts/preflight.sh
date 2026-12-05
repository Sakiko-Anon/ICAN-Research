#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
bash -n "$RUN/scripts/env.sh" "$RUN/scripts/run_case.sh" "$RUN/scripts/export_case.sh" "$RUN/scripts/runtime.sh" "$RUN/scripts/run_stage.sh"
"$PYTHON" -c 'import ast,json,pathlib; r=pathlib.Path("/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01"); [ast.parse(p.read_text()) for p in (r/"scripts").glob("*.py")]; print([(p.name,json.loads(p.read_text())[0]["prompt"]) for p in sorted((r/"cases").glob("*.json"))])'
