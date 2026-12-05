#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
python "$run/scripts/build_chain.py" > "$run/logs/build_chain.log" 2>&1
for spec in 'Cow walk_forward 42 chain' 'Pig turn_around 42 prompt' 'Sheep jump_up 42 prompt' 'Cow walk_forward 43 base' 'Cow walk_forward 43 chain' 'Pig turn_around 43 base' 'Pig turn_around 43 prompt'; do
    bash "$run/scripts/sample.sh" $spec || exit 1
done