#!/usr/bin/env bash
set -euo pipefail

blender=${MOCAP_WINDOWS_BLENDER:-'/mnt/c/Program Files/Blender Foundation/Blender 4.5/blender.exe'}
if [[ "${1:-}" == -P && "${2:-}" == */utils/blender_mesh_utils.py ]]; then
    source_script=$2
    shift 2
    scratch=${MOCAP_RENDER_TMP:-"$PWD/.setup_work/windows-render"}
    mkdir -p "$scratch"
    portable_script=$(mktemp "$scratch/render-XXXXXXXX.py")
    trap 'rm -f -- "$portable_script"' EXIT
    grep -Fq "file_name = obj_path.split('/')[-1]" "$source_script"
    sed "s@file_name = obj_path.split('/')\[[-]1\]@file_name = os.path.basename(obj_path)@" \
        "$source_script" > "$portable_script"
    grep -Fq "file_name = os.path.basename(obj_path)" "$portable_script"
    set -- -P "$portable_script" "$@"
fi

arguments=()
for argument in "$@"; do
    if [[ "$argument" == /mnt/[a-z]/* ]]; then
        argument=$(wslpath -m "$argument")
    fi
    arguments+=("$argument")
done
"$blender" --factory-startup --python-exit-code 1 "${arguments[@]}"
