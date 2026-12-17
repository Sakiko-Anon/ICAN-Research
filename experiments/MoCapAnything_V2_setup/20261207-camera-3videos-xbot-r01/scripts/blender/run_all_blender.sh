#!/usr/bin/env bash
set -euo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01
for v in video01 video02 video03; do
  echo "=== BLENDER $v START $(date) ==="
  bash "$EXP/scripts/blender/run_bvh_to_character.sh" "$v"
  echo "=== BLENDER $v END $(date) ==="
done
