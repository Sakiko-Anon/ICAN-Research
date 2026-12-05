#!/usr/bin/env bash
set -euo pipefail
arguments=()
for argument in "$@"; do
    if [[ "$argument" == -vsync ]]; then
        argument=-fps_mode
    fi
    arguments+=("$argument")
done
exec "${MOCAP_FFMPEG_BIN:?set the bundled FFmpeg path}" "${arguments[@]}"
