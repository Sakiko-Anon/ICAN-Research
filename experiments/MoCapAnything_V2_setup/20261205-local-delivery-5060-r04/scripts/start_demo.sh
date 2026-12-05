#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MOCAP_RUN_DIR=${MOCAP_RUN_DIR:-"$run_dir"}
export BLENDER_BIN="$run_dir/scripts/blender_windows.sh"
env_dir=${MOCAP_ENV_DIR:-$HOME/miniconda3/envs/mocapanything_v2}
export MOCAP_FFMPEG_BIN
MOCAP_FFMPEG_BIN=$("$env_dir/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
export IMAGEIO_FFMPEG_EXE="$run_dir/scripts/ffmpeg_compat.sh"
exec bash "$run_dir/../20261205-full-setup-5060-r03/scripts/start_demo.sh" "$@"
