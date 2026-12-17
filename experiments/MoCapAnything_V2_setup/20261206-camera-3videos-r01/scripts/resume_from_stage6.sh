#!/usr/bin/env bash
set -eo pipefail
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate mocapanything_v2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
WORK=$EXP/preprocessing/work
LOG=$EXP/logs/preprocessing/resume_stage6plus.log
export BLENDER=/home/felix/blender-4.0.2-linux-x64/blender
export PYTHON=/home/felix/miniconda3/envs/mocapanything_v2/bin/python
export DATA_ROOT=$WORK/Truebone_Z-OO
export ZOO_ROOT=$WORK/zoo
export VIDEO_ROOT=$WORK/videos
export HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890
export PYTHONPATH=$REPO
FFMPEG_DIR=$(dirname "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')")
export PATH="$FFMPEG_DIR:$PATH"
cd "$REPO"
# Some preprocess scripts hardcode relative ./zoo; point that at this experiment zoo without copying.
if [[ -e "$REPO/zoo" && ! -L "$REPO/zoo" ]]; then
  echo "ERROR: $REPO/zoo exists and is not a symlink; refuse to overwrite" >&2
  exit 1
fi
ln -sfn "$WORK/zoo" "$REPO/zoo"
# videos similarly if needed
if [[ -e "$REPO/videos" && ! -L "$REPO/videos" ]]; then
  echo "ERROR: $REPO/videos exists and is not a symlink; refuse to overwrite" >&2
  exit 1
fi
ln -sfn "$WORK/videos" "$REPO/videos"
{
  echo "RESUME $(date)"
  pip install sentencepiece -i https://pypi.org/simple --trusted-host pypi.org --trusted-host files.pythonhosted.org
  python -c "import sentencepiece; print('sentencepiece', sentencepiece.__version__)"
  echo "bvh files:" $(find -L zoo/bvh -name '*.bvh' | wc -l)
  STAGES="extract_pose,species_info,scale_cache,render_videos,extract_frames,preprocess_image_only" \
    bash preprocess/run_pipeline.sh
  echo "RESUME_END $(date) EXIT=$?"
} 2>&1 | tee "$LOG"
