#!/usr/bin/env bash
set -euo pipefail
blender=${MOCAP_WINDOWS_BLENDER:-'/mnt/c/Program Files/Blender Foundation/Blender 4.5/blender.exe'}
arguments=()
for argument in "$@"; do
  if [[ "$argument" == /mnt/[a-z]/* ]]; then
    argument=$(wslpath -m "$argument")
  fi
  arguments+=("$argument")
done
exec "$blender" "${arguments[@]}"
