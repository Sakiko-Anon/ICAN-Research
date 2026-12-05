#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
python "$run/scripts/build_chain.py" Sheep > "$run/logs/sheep_chain.log" 2>&1
python "$run/scripts/chain_guide.py" >> "$run/logs/sheep_chain.log" 2>&1
bash "$run/scripts/chaintrack.sh" 42 43
for seed in 42 43; do bash "$run/scripts/sample.sh" Sheep jump_up "$seed" chain; done