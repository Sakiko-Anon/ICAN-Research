#!/bin/bash
set -euo pipefail
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01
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
    local group="$1" seed="$2" tag="$3"
    local out="$RUN/outputs/$tag/samples"
    if [[ -f "$out/performance.json" ]] && "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$out/performance.json"; then
        echo "SKIP completed $tag"
        return
    fi
    echo "RUN $tag group=$group seed=$seed frames=0,19,28,39,-1"
    if KEYFRAME_GROUP="$group" "$PYTHON" "$RUN/scripts/run_keyframe.py" \
        --exp_dir "$EXP" --model_path "$CHECKPOINT" --output_dir "$out" \
        --test_cases_json "$RUN/inputs/$group.json" --seed "$seed" \
        --num_repetitions 1 --batch_size 1 --inbetween --keep_frames '0,19,28,39,-1' \
        --gt_start_frame 0 --only_save_motion > "$RUN/logs/$tag.log" 2>&1; then
        echo "COMPLETED $tag"
    else
        echo "FAILED $tag (log retained)"
        return 1
    fi
}
for group in z e; do
    for seed in 42 43; do
        run_keyframe "$group" "$seed" "${group}_${seed}"
    done
    run_keyframe "${group}_cf" 42 "${group}_cf_42"
done
echo ALL_REQUESTED_MODEL_RUNS_COMPLETED
