#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
exp="$repo/outputs/unimate_uniml3d_f60_v3"
[[ -f "$run/inputs/chain_cases.json" ]]
for seed in "$@"; do
    out="$run/outputs/Sheep_jump_up_chaintrack_$seed"
    mkdir "$out"
    (set -x
    python "$root/work_tmp/alpaca_sample_with_metrics.py" --exp_dir "$exp" --model_path "$exp/checkpoints/checkpoint_step_150000.pt" --output_dir "$out/samples" --test_cases_json "$run/inputs/chain_cases.json" --seed "$seed" --num_repetitions 1 --batch_size 1 --motion_edit --keep_joints root --gt_start_frame 0 > "$out/sample.log" 2>&1
    bash scripts/run_animate_motion.sh "$out/samples/motion_edit" "$out/samples/animated" > "$out/export.log" 2>&1) > "$out/driver.log" 2>&1
done