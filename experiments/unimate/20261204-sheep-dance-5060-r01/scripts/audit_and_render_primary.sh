#!/bin/bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PYTHONDONTWRITEBYTECODE=1
blender -b --factory-startup --python-exit-code 1 \
    --python "$run/scripts/audit_skins.py" -- --groups primary \
    > "$run/logs/audit_primary.log" 2>&1
python "$run/scripts/render_previews.py" --groups primary \
    > "$run/logs/render_primary.log" 2>&1
