#!/bin/bash
set -euo pipefail
TAG=${1:?tag}
source "$(dirname "$0")/env.sh"
JOB="$RUN/jobs/$TAG.json"
test -s "$JOB"
OUT="$RUN/exports/$TAG"
LOG="$RUN/logs/${TAG}_export.log"
mkdir -p "$OUT"
{
  echo "START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  bash scripts/run_animate_motion.sh "$RUN/outputs/$TAG/motion_expand" "$OUT"
  echo "END_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> "$LOG" 2>&1
"$PYTHON" - "$JOB" "$OUT" >> "$LOG" 2>&1 <<'PY'
import json, sys
from pathlib import Path
job = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
files = sorted(out.glob('*.glb')) + sorted(out.glob('*.fbx'))
assert len(list(out.glob('*.glb'))) == 1 and len(list(out.glob('*.fbx'))) == 1, files
assert all(p.stat().st_size > 0 for p in files)
print('EXPORT_VERIFIED', job['tag'], [(p.name, p.stat().st_size) for p in files])
PY
