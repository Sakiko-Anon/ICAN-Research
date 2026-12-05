#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MOCAP_RUN_DIR="$run_dir"
export BLENDER_BIN="$run_dir/scripts/blender_windows.sh"
export MOCAP_RENDER_TMP="$run_dir/intermediate/render-bridge"
exec bash "$run_dir/../20261205-zoo-smoke-5060-r01/scripts/run.sh" zoo 'Jaguar#Jaguar-Run_y60.mp4'
