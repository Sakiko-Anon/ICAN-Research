#!/usr/bin/env bash
set -euo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01
PY=/home/felix/miniconda3/envs/mocapanything_v2/bin/python

echo "=== RERUN VIDEO01 (371) ==="
bash "$EXP/scripts/run_video.sh" video01
$PY "$EXP/scripts/verify_full_video.py" video01 371

echo "=== RERUN VIDEO02 (411) ==="
bash "$EXP/scripts/run_video.sh" video02
$PY "$EXP/scripts/verify_full_video.py" video02 411

echo "=== RERUN VIDEO03 (362) ==="
bash "$EXP/scripts/run_video.sh" video03
$PY "$EXP/scripts/verify_full_video.py" video03 362

echo "=== ALL 3 VIDEOS INFERENCE + VERIFY DONE ==="
