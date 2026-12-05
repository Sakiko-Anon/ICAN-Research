#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
# Complete the matched seed test for the Sheep intervention.
bash "$run/scripts/sample.sh" Sheep jump_up 43 base
bash "$run/scripts/guided.sh" 42 43