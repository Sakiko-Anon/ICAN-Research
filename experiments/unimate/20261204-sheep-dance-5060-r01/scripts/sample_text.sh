#!/bin/bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
project=$(cd "$run/../../.." && pwd)
previous="$run/../20261204-farm-rig-5060-r01"
root="$project/unimate"
repo="$root/UniMate_Local/UniMate"
group=$1
seed=$2
prompts=$3
out="$run/outputs/${group}_${seed}"
if [[ -e "$out" ]]; then
    echo "Refusing to overwrite $out" >&2
    exit 2
fi
mkdir -p "$run/outputs"
mkdir "$out"
exec > "$out/driver.log" 2>&1
set -x
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PATH="$HOME/bin:$PATH" PYTHONPATH="$repo:$CONDA_PREFIX/lib/python3.10/site-packages" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$HOME/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$run/logs/mpl" XDG_CACHE_HOME="$run/logs/cache" TMPDIR="$run/logs/tmp"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
asset="$previous/inputs/SheepChain"
cd "$repo"
exp="$repo/outputs/unimate_uniml3d_f60_v3"
checkpoint="$exp/checkpoints/checkpoint_step_150000.pt"
python "$root/work_tmp/alpaca_sample_with_metrics.py" \
    --exp_dir "$exp" --model_path "$checkpoint" --output_dir "$out/samples" \
    --test_cases_json "$prompts" --asset "$asset" \
    --seed "$seed" --cfg_scale 3.0 --num_repetitions 1 --batch_size 1 \
    > "$out/sample.log" 2>&1
bash scripts/run_animate_motion.sh "$out/samples" > "$out/export.log" 2>&1
date -Is
