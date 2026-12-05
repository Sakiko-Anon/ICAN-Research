#!/usr/bin/env bash
set -euo pipefail

run_dir=${MOCAP_RUN_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
workspace=$(cd -- "$run_dir/../../.." && pwd)
repo=$workspace/MoCapAnything_V2
variant=${1:?use zoo, obj, or wild}
clip=${2:-}
env_dir=${MOCAP_ENV_DIR:-$HOME/miniconda3/envs/mocapanything_v2}
python=$env_dir/bin/python
case "$variant" in zoo|obj|wild) ;; *) exit 2 ;; esac

export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo"
export HF_HOME=${HF_HOME:-$env_dir/.mocap-hf}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export BLENDER_BIN=${BLENDER_BIN:-$HOME/blender-4.0.2-linux-x64/blender}
export MOCAP_ENV_LIB=${MOCAP_ENV_LIB:-$env_dir/lib}
export MPLCONFIGDIR="$run_dir/intermediate/matplotlib"
export XDG_CACHE_HOME="$run_dir/intermediate/cache"
export TMPDIR="$run_dir/intermediate/tmp"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
unset SHARD_ID SHARD_COUNT
mkdir -p "$run_dir/logs" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TMPDIR"

cd "$repo"
attempt="$run_dir/outputs/$variant"
mkdir -p "$run_dir/outputs"
mkdir "$attempt"
config="$attempt/config.yaml"
exec > >(tee "$run_dir/logs/$variant.log") 2>&1
date --iso-8601=seconds
git rev-parse HEAD
"$python" - "$config" "$attempt" "$variant" "$clip" <<'PY'
from pathlib import Path
import sys

import yaml

config_path, attempt, variant, clip = sys.argv[1:]
attempt = Path(attempt)
config = yaml.safe_load(Path(f"demo/configs/demo_{variant}.yaml").read_text())
if clip:
    video_root = Path(config["data"]["video_roots"][0])
    source = (video_root / clip).resolve(strict=True)
    if source.parent != video_root.resolve():
        raise ValueError(f"Expected a clip directly inside {video_root}")
    selected = attempt / "input" / video_root.name
    selected.mkdir(parents=True)
    (selected / source.name).symlink_to(source)
    config["data"]["video_roots"] = [str(selected)]
config["data"]["frames_tmp_root"] = str(attempt / "frames")
config["output"]["save_dir"] = str(attempt / "results")
Path(config_path).write_text(yaml.safe_dump(config, sort_keys=False))
PY

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$run_dir/logs/$variant-gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
printf 'Command: %q inference/video2pose2rot.py --config %q\n' "$python" "$config"
status=0
"$python" inference/video2pose2rot.py --config "$config" || status=$?
printf '%s\n' "$status" > "$attempt/exit-code"
date --iso-8601=seconds
exit "$status"
