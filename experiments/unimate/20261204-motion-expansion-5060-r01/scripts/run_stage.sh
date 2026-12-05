#!/bin/bash
set -euo pipefail
STAGE=${1:?audit/analyze/render/compare/verify}
TAG=${2:-}
source "$(dirname "$0")/env.sh"
case "$STAGE" in
  audit)
    blender -b --factory-startup --python-exit-code 1 --python "$RUN/scripts/audit_roundtrip.py" -- "$TAG" >> "$RUN/logs/${TAG}_roundtrip.log" 2>&1
    ;;
  analyze)
    "$PYTHON" "$RUN/scripts/analyze_motion.py" "$TAG" >> "$RUN/logs/${TAG}_analysis.log" 2>&1
    ;;
  render)
    "$PYTHON" "$RUN/scripts/render_skin.py" "$TAG" >> "$RUN/logs/${TAG}_render.log" 2>&1
    ;;
  compare)
    TAG20=${3:?second tag}
    "$PYTHON" "$RUN/scripts/compare_overlap.py" "$TAG" "$TAG20" >> "$RUN/logs/${TAG}_overlap_comparison.log" 2>&1
    ;;
  verify)
    "$PYTHON" "$RUN/scripts/verify_experiment.py" >> "$RUN/logs/verify.log" 2>&1
    ;;
  *) echo "Unknown stage $STAGE" >&2; exit 2 ;;
esac
