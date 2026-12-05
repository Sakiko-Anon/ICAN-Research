#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
python "$run/scripts/measure.py" | tee "$run/logs/measure.log"