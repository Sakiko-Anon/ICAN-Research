#!/bin/bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PYTHONDONTWRITEBYTECODE=1
blender -b --factory-startup --python-exit-code 1 \
    --python "$run/scripts/audit_skins.py" -- --groups simple_head_tap --seeds 42 43 44 \
    > "$run/logs/audit_simple_head_tap.log" 2>&1
python "$run/scripts/render_previews.py" --groups simple_head_tap --seeds 42 43 44 \
    > "$run/logs/render_simple_head_tap.log" 2>&1
python "$run/scripts/verify_artifacts.py" --groups simple_head_tap \
    > "$run/logs/verify_simple_head_tap.log" 2>&1
