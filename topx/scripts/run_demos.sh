#!/usr/bin/env bash
# One-click TopX demo runner (uses isolated `topx` conda env and cached weights in topx/models/)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOPX_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PATH="/home/felix/miniconda3/envs/topx/bin:$PATH"
export CKPT="$TOPX_ROOT/models/topx.pt"
export OUT="${OUT:-$TOPX_ROOT/../experiments/Box2TopX/20261221-box2topx-r01/runs/official_demos}"
cd "$TOPX_ROOT/TopX-OOD-Code"
bash demo/run_demos.sh
