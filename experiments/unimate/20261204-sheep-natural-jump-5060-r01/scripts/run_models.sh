#!/bin/bash
set -euo pipefail
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-natural-jump-5060-r01
REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
EXP="$REPO/outputs/unimate_uniml3d_f60_v3"
CHECKPOINT="$EXP/checkpoints/checkpoint_step_150000.pt"
PYTHON=/home/felix/miniconda3/envs/unimate/bin/python
export PYTHONPATH="$REPO:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$RUN/logs/mpl" TMPDIR="$RUN/logs/tmp" XDG_CACHE_HOME="$RUN/logs/cache"
mkdir -p "$RUN/logs" "$MPLCONFIGDIR" "$TMPDIR" "$XDG_CACHE_HOME"
cd "$REPO"
run_keyframe() {
    local group="$1" seed="$2" frames="$3" tag="$4"
    local out="$RUN/outputs/$tag/samples"
    if [[ -f "$out/performance.json" ]] && "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$out/performance.json"; then
        echo "SKIP completed $tag"
        return
    fi
    echo "RUN $tag group=$group seed=$seed frames=$frames"
    if KEYFRAME_GROUP="$group" "$PYTHON" "$RUN/scripts/run_keyframe.py" \
        --exp_dir "$EXP" --model_path "$CHECKPOINT" --output_dir "$out" \
        --test_cases_json "$RUN/inputs/$group.json" --seed "$seed" \
        --num_repetitions 1 --batch_size 1 --inbetween --keep_frames "$frames" \
        --gt_start_frame 0 --only_save_motion > "$RUN/logs/$tag.log" 2>&1; then
        echo "COMPLETED $tag"
    else
        echo "FAILED $tag (log retained)"
        return 1
    fi
}
for group in a b; do
    if [[ "$group" == a ]]; then frames='0,-1'; else frames='0,28,-1'; fi
    for seed in 42 43; do
        run_keyframe "$group" "$seed" "$frames" "${group}_${seed}"
    done
    run_keyframe "${group}_cf" 42 "$frames" "${group}_cf_42"
done
if [[ "${RUN_D:-0}" == 1 ]]; then
    for seed in 42 43; do
        run_keyframe d "$seed" '0,19,28,39,-1' "d_${seed}"
    done
    run_keyframe d_cf 42 '0,19,28,39,-1' d_cf_42
fi
echo ALL_REQUESTED_MODEL_RUNS_COMPLETED
