#!/bin/bash
set -euo pipefail
RUN="$(cd "$(dirname "$0")/.." && pwd)"
OLD="$(dirname "$RUN")/20261204-sheep-observed-velocity-ablation-5060-r01"
REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
EXP="$REPO/outputs/unimate_uniml3d_f60_v3"
PYTHON=/home/felix/miniconda3/envs/unimate/bin/python
export PYTHONPATH="$REPO:/home/felix/miniconda3/envs/unimate/lib/python3.10/site-packages"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="$RUN/logs/mpl" TMPDIR="$RUN/logs/tmp" XDG_CACHE_HOME="$RUN/logs/cache"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$XDG_CACHE_HOME"
cd "$REPO"
for pair in e:42 e:43 e_cf:42; do
    group="${pair%:*}"; seed="${pair#*:}"; tag="h${group#e}_$seed"
    out="$RUN/outputs/$tag/samples"
    if [[ -f "$out/performance.json" ]] && "$PYTHON" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "completed")' "$out/performance.json"; then
        echo "SKIP $tag"; continue
    fi
    echo "RUN $tag"
    KEYFRAME_GROUP="$group" "$PYTHON" "$RUN/scripts/run_keyframe.py" --exp_dir "$EXP" --model_path "$EXP/checkpoints/checkpoint_step_150000.pt" --output_dir "$out" --test_cases_json "$OLD/inputs/$group.json" --seed "$seed" --num_repetitions 1 --batch_size 1 --inbetween --keep_frames '0,19,28,39,-1' --gt_start_frame 0 --only_save_motion > "$RUN/logs/$tag.log" 2>&1
done
"$PYTHON" "$RUN/scripts/prepare_exports.py" > "$RUN/logs/prepare_exports.log" 2>&1
bash "$RUN/scripts/export_glbs.sh" > "$RUN/logs/export_glbs.log" 2>&1
blender -b --factory-startup --python-exit-code 1 --python "$RUN/scripts/audit_skins.py" > "$RUN/logs/audit_skins.log" 2>&1
"$PYTHON" "$RUN/scripts/render_comparisons.py" > "$RUN/logs/render_comparisons.log" 2>&1
echo PIPELINE_DONE
