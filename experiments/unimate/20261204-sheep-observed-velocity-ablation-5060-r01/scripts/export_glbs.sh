#!/bin/bash
set -euo pipefail
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01
REPO=/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate unimate
export PYTHONPATH="$REPO:$CONDA_PREFIX/lib/python3.10/site-packages" PATH="$HOME/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$RUN/logs/mpl" TMPDIR="$RUN/logs/tmp" XDG_CACHE_HOME="$RUN/logs/cache"
cd "$REPO"
while IFS= read -r tag; do
    if [[ -f "$RUN/exports/glb/$tag/Sheep-$tag-rep_0-0.glb" ]]; then
        echo "SKIP existing $tag"
        continue
    fi
    echo "EXPORT $tag"
    bash scripts/run_animate_motion.sh "$RUN/exports/manifests/$tag" "$RUN/exports/glb/$tag" \
        > "$RUN/logs/export_$tag.log" 2>&1
done < <(/home/felix/miniconda3/envs/unimate/bin/python -c 'import json,sys; print("\n".join(x["tag"] for x in json.load(open(sys.argv[1]))))' "$RUN/exports/jobs.json")
echo ALL_REQUESTED_GLBS_EXPORTED
