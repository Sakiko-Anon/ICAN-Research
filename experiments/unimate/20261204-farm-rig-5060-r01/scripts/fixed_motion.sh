#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
python "$run/scripts/fixed_motion.py" > "$run/logs/fixed_motion.log" 2>&1