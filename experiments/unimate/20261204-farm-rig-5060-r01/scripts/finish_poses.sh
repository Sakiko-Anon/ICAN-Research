#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
blender -b --factory-startup --python-exit-code 1 --python "$run/scripts/restfloor.py" > "$run/logs/rest_floor.log" 2>&1
python "$run/scripts/finish_poses.py" > "$run/logs/finish_poses.log" 2>&1
for seed in 42 43; do
    d="$run/outputs/Sheep_jump_up_finish_$seed"
    (set -x; bash scripts/run_animate_motion.sh "$d/samples" > "$d/export.log" 2>&1) > "$d/driver.log" 2>&1
done