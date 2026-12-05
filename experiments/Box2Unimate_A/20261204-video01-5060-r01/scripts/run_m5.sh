#!/usr/bin/env bash
set -u
cd -- "$(dirname -- "$0")/.." || exit 1
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/home/felix/miniconda3/envs/unimate/bin/python
log=logs/m5_runner.log
start=$(date -Iseconds)
printf 'RUN_START %s Beijing (Asia/Shanghai, UTC+8)\n' "$start" >> "$log"
"$python" -B scripts/m5_stitch.py >> "$log" 2>&1
code=$?
end=$(date -Iseconds)
printf 'RUN_END %s Beijing (Asia/Shanghai, UTC+8) exit=%s\n' "$end" "$code" >> "$log"
"$python" -B - "$start" "$end" "$code" <<'PY'
import json
import sys
from pathlib import Path
start, end, code = sys.argv[1:]
status = dict(stage="M5", status="PASS" if code == "0" else "FAIL",
              RUN_START=start, RUN_END=end, timezone="Asia/Shanghai", exit=int(code),
              device="CPU", validation="intermediate/m5/validation.json", m6_plus_started=False)
Path("logs/m5_status.json").write_text(json.dumps(status, indent=2) + "\n")
PY
exit "$code"
