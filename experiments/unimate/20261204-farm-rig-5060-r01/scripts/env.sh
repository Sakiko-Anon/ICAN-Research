run=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=$(cd "$run/../../.." && pwd)/unimate
repo="$root/UniMate_Local/UniMate"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PYTHONPATH="$repo:$CONDA_PREFIX/lib/python3.10/site-packages" PATH="$HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 HF_HOME="$HOME/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR="$run/logs/mpl" TMPDIR="$run/logs/tmp" XDG_CACHE_HOME="$run/logs/cache"
cd "$repo"