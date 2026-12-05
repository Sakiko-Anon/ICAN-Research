#!/bin/bash
set -euo pipefail
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01
REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate unimate
export PYTHONPATH="$REPO:$CONDA_PREFIX/lib/python3.10/site-packages" PATH="$HOME/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$RUN/logs/mpl" TMPDIR="$RUN/logs/tmp" XDG_CACHE_HOME="$RUN/logs/cache"
cd "$REPO"
for case in jump bow; do
    for tag in "${case}_reference" "${case}_linear" "${case}_aligned_42" "${case}_aligned_43"; do
        echo "EXPORT $tag"
        bash scripts/run_animate_motion.sh "$RUN/exports/manifests/$tag" "$RUN/exports/glb/$tag" \
            > "$RUN/logs/export_$tag.log" 2>&1
    done
done
echo ALL_GLBS_EXPORTED
