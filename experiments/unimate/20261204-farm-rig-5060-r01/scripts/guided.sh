#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
exp="$repo/outputs/unimate_uniml3d_f60_v3"
if [[ ! -f "$run/inputs/guide_cases.json" ]]; then python "$run/scripts/guide.py" > "$run/logs/guide_build.log" 2>&1; fi
for seed in "$@"; do
    out="$run/outputs/Sheep_jump_up_guided_$seed"
    mkdir "$out"
    (set -x
    python "$root/work_tmp/alpaca_sample_with_metrics.py" --exp_dir "$exp" --model_path "$exp/checkpoints/checkpoint_step_150000.pt" --output_dir "$out/samples" --test_cases_json "$run/inputs/guide_cases.json" --seed "$seed" --num_repetitions 1 --batch_size 1 --inbetween --keep_frames 0,12,19,29,39,46,59 --gt_start_frame 0 > "$out/sample.log" 2>&1
    bash scripts/run_animate_motion.sh "$out/samples/inbetween" "$out/samples/animated" > "$out/export.log" 2>&1) > "$out/driver.log" 2>&1
done