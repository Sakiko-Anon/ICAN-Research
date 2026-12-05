#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
tools_dir="$run_dir/../20261205-zoo-smoke-5060-r01/scripts"
export MOCAP_RUN_DIR="$run_dir"
export BLENDER_BIN="$tools_dir/blender_windows.sh"
for variant in "${@:-zoo}"; do
    bash "$tools_dir/run.sh" "$variant"
done
