#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
blender -b --factory-startup --python-exit-code 1 --python "$run/scripts/inspect_scene.py" -- "$@"