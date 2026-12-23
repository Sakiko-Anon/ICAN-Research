#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/d/Projects/SSH/ican"
EXP="$ROOT/experiments/Box2TopX/20261222-topx-position-rotation-control-r01"
source /home/felix/miniconda3/etc/profile.d/conda.sh

echo "=== [1/7] Encode missing Llama-3 captions (N01-N06, S08-S10) ==="
conda activate llm2vec
python "$ROOT/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_llm2vec.py" \
  --backbone llama3 --mode nf4_gpu \
  --merged_dir /home/felix/hf-cache/llama3_llm2vec/merged_llm2vec_llama3 \
  --job "$EXP/embeddings/encode_missing_captions_job.json" \
  --out_dir "$EXP/embeddings"

echo "=== [2/7] Build S01-S10, N01-N12, DancingBox inputs + ZERO-LEAKAGE unit tests ==="
conda activate topx
python "$EXP/scripts/build_datasets_and_tests.py"

echo "=== [3/7] Stage 3/4 TopX ablations (synthetic + dev + held-out test) ==="
python "$EXP/scripts/run_stage3_4.py" --split synthetic
python "$EXP/scripts/run_stage3_4.py" --split dev
python "$EXP/scripts/run_stage3_4.py" --split test

echo "=== [4/7] Stage 5 DancingBox real Simple_Test 6-clip chain ==="
python "$EXP/scripts/run_stage5_dancingbox.py"

echo "=== [5/7] Stage 4 UniMate U1 cross-model baseline ==="
export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
conda activate unimate
python "$EXP/scripts/run_stage4_unimate.py"

echo "=== [6/7] Analyze metrics & generate plots ==="
python "$EXP/scripts/analyze_and_plot.py"

echo "=== [7/7] Render comparison videos, contact sheets & Blender exports ==="
conda activate s1bbox
python "$EXP/scripts/render_videos_and_sheets.py"
python "$EXP/scripts/export_blender_anims.py"

echo "=== ALL DONE: $EXP ==="
