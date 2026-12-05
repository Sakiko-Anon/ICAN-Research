#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
blender -b --factory-startup --python-exit-code 1 --python "$run/scripts/scenes.py" > "$run/logs/scenes.log" 2>&1