#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MOCAP_RUN_DIR="$run_dir"
exec bash "$run_dir/../20261205-local-delivery-5060-r04/scripts/start_demo.sh" "$@"
