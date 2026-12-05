#!/bin/bash
set -euo pipefail
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01
REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
EXP="$REPO/outputs/unimate_uniml3d_f60_v3"
CHECKPOINT="$EXP/checkpoints/checkpoint_step_150000.pt"
PYTHON=/home/felix/miniconda3/envs/unimate/bin/python
export PYTHONPATH="$REPO:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$RUN/logs/mpl" TMPDIR="$RUN/logs/tmp" XDG_CACHE_HOME="$RUN/logs/cache"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$XDG_CACHE_HOME"
cd "$REPO"
run_keyframe() {
    local case="$1" mode="$2" seed="$3" tag="$4"
    local out="$RUN/outputs/$tag/samples"
    if [[ -f "$out/performance.json" ]] && "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$out/performance.json"; then
        echo "SKIP completed $tag"
        return
    fi
    echo "RUN $tag case=$case mode=$mode seed=$seed"
    KEYFRAME_MODE="$mode" KEYFRAME_CASE="$case" "$PYTHON" "$RUN/scripts/run_keyframe.py" \
        --exp_dir "$EXP" --model_path "$CHECKPOINT" --output_dir "$out" \
        --test_cases_json "$RUN/inputs/$case.json" --seed "$seed" \
        --num_repetitions 1 --batch_size 1 --inbetween --keep_frames 0,-1 \
        --gt_start_frame 0 --only_save_motion > "$RUN/logs/$tag.log" 2>&1
}
for case in jump bow; do
    for mode in raw aligned; do
        for seed in 42 43; do
            run_keyframe "$case" "$mode" "$seed" "${case}_${mode}_${seed}"
        done
    done
done
run_keyframe jump_cf aligned 42 jump_cf_aligned_42
run_keyframe bow_cf aligned 42 bow_cf_aligned_42
if [[ ! -f "$RUN/outputs/jump_text_42/samples/performance.json" ]] || ! "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$RUN/outputs/jump_text_42/samples/performance.json"; then
    echo "RUN jump_text_42"
    KEYFRAME_MODE=text KEYFRAME_CASE=jump "$PYTHON" "$RUN/scripts/run_keyframe.py" \
        --exp_dir "$EXP" --model_path "$CHECKPOINT" \
        --output_dir "$RUN/outputs/jump_text_42/samples" \
        --test_cases_json "$RUN/inputs/text_jump.json" --seed 42 \
        --num_repetitions 1 --batch_size 1 --only_save_motion \
        > "$RUN/logs/jump_text_42.log" 2>&1
fi
echo "ALL_MODEL_RUNS_COMPLETED"
