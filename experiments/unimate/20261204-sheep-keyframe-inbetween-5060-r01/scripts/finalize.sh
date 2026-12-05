#!/bin/bash
set -euo pipefail
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01
REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
PYTHON=/home/felix/miniconda3/envs/unimate/bin/python
export PYTHONPATH="$REPO:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$RUN/logs/mpl" TMPDIR="$RUN/logs/tmp" XDG_CACHE_HOME="$RUN/logs/cache"
cd "$REPO"
"$PYTHON" "$RUN/scripts/analyze.py" > "$RUN/logs/analyze.log" 2>&1
"$PYTHON" "$RUN/scripts/prepare_exports.py" > "$RUN/logs/prepare_exports.log" 2>&1
bash "$RUN/scripts/export_glbs.sh" > "$RUN/logs/export_glbs_driver.log" 2>&1
blender -b --factory-startup --python-exit-code 1 --python "$RUN/scripts/audit_skins.py" > "$RUN/logs/audit_skins.log" 2>&1
"$PYTHON" "$RUN/scripts/render_comparisons.py" > "$RUN/logs/render_comparisons.log" 2>&1
"$PYTHON" "$RUN/scripts/verify.py" > "$RUN/logs/verify.log" 2>&1
"$PYTHON" "$RUN/scripts/generate_report.py" > "$RUN/logs/generate_report.log" 2>&1
"$PYTHON" "$RUN/scripts/verify.py" > "$RUN/logs/verify.log" 2>&1
echo FINALIZATION_COMPLETED
