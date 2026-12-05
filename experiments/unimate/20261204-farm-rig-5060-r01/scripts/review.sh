#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
bash "$run/scripts/geometry.sh" > "$run/logs/geometry_final.log" 2>&1
blender -b --factory-startup --python-exit-code 1 --python "$run/scripts/surface.py" > "$run/logs/surfaces.log" 2>&1
bash "$run/scripts/measure.sh"
