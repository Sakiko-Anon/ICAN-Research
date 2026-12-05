#!/bin/bash
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
for i in {1..100}; do
    grep -q PIPELINE_DONE "$R/logs/driver.log" && break
    sleep 5
done
grep -q PIPELINE_DONE "$R/logs/driver.log"
export PATH="$HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$R/logs/tmp"
set +e
/home/felix/miniconda3/envs/unimate/bin/python "$R/scripts/verify.py" > "$R/logs/verify.log" 2>&1
a=$?
blender -b --factory-startup --python-exit-code 1 --python "$R/scripts/export_check_fbx.py" > "$R/logs/fbx.log" 2>&1
b=$?
echo "internal_validation=$a fbx_validation=$b"
exit $((a||b))
