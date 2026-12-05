#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
translated=()
while (($#)); do
    argument=$1
    shift
    translated+=("$argument")
    if [[ "$argument" == --character-folder ]]; then
        translated+=("$(realpath -- "${1:?missing character folder}")")
        shift
    fi
done
exec bash "$run_dir/../20261205-full-setup-5060-r03/scripts/blender_windows.sh" "${translated[@]}"
