#!/bin/bash
set -euo pipefail
run=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$run/../../.." && pwd)/unimate
repo="$root/UniMate_Local/UniMate"
old="$root/UniMate_Local/artifacts/farm_animals"
animal=$1; action=$2; seed=$3; variant=$4
out="$run/outputs/${animal}_${action}_${variant}_${seed}"
mkdir "$out"
exec > "$out/driver.log" 2>&1
set -x
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PATH="$HOME/bin:$PATH" PYTHONPATH="$repo:$CONDA_PREFIX/lib/python3.10/site-packages" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$HOME/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$run/logs/mpl" XDG_CACHE_HOME="$run/logs/cache" TMPDIR="$run/logs/tmp"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
asset="$old/$animal/canonical"
casefile="$old/$animal/$action/test_cases.json"
if [[ $variant == chain ]]; then
    asset="$run/inputs/Cow"
    if [[ $animal == Sheep ]]; then asset="$run/inputs/SheepChain"; fi
fi
if [[ $variant == prompt ]]; then casefile="$run/inputs/${animal}_prompt.json"; fi
cd "$repo"
exp="$repo/outputs/unimate_uniml3d_f60_v3"
python "$root/work_tmp/alpaca_sample_with_metrics.py" --exp_dir "$exp" --model_path "$exp/checkpoints/checkpoint_step_150000.pt" --output_dir "$out/samples" --test_cases_json "$casefile" --asset "$asset" --seed "$seed" --num_repetitions 1 --batch_size 1 > "$out/sample.log" 2>&1
bash scripts/run_animate_motion.sh "$out/samples" > "$out/export.log" 2>&1
date -Is