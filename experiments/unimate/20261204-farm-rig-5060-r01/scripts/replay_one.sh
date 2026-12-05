#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
python "$run/scripts/replay_one.py" "$1"