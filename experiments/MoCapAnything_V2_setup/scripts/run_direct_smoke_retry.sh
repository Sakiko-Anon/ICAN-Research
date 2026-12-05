#!/usr/bin/env bash
set -u
export TZ=Asia/Shanghai
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
T=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup
STAMP=$(date '+%Y%m%d-%H%M%S')
LOG=$EXP/logs/direct_smoke_retry_${STAMP}.log
cd "$T"
{
  echo "BEGIN direct_smoke_retry $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "Fix: previous RMBG fail was CLI typo --local-dir-use-symlinks; proxies unset; HF flaky."
  source .setup_work/runtime.sh
  export HF_HOME="$CONDA_PREFIX/.mocap-hf"
  export HF_HUB_CACHE="$CONDA_PREFIX/.mocap-hf/hub"
  export HF_XET_CACHE="$CONDA_PREFIX/.mocap-hf/xet"
  mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
  echo "HF_HOME=$HF_HOME"
  curl -sS -o /dev/null -w 'precheck_hf=%{http_code} time=%{time_total}\n' --connect-timeout 15 https://huggingface.co || echo precheck_hf_failed
  set -o pipefail
  attempt=1
  RMBG_EXIT=1
  while [ $attempt -le 4 ]; do
    echo "=== RMBG attempt $attempt ==="
    python .setup_work/hf-retry-resume.py download briaai/RMBG-1.4 --max-workers 1 2>&1 | tee -a logs/hf-rmbg-direct.log
    RMBG_EXIT=${PIPESTATUS[0]}
    echo "RMBG_DOWNLOAD_EXIT=$RMBG_EXIT attempt=$attempt"
    if [ "$RMBG_EXIT" = 0 ]; then break; fi
    sleep $((attempt * 20))
    attempt=$((attempt+1))
  done
  if [ "$RMBG_EXIT" != 0 ]; then
    echo "STOP: RMBG still failed after retries"
    echo "DIRECT_SMOKE_EXIT=rmbg_failed"
    echo "END $(date '+%Y-%m-%d %H:%M:%S %z')"
    exit 3
  fi
  attempt=1
  DINO_EXIT=1
  while [ $attempt -le 4 ]; do
    echo "=== DINOv2 attempt $attempt ==="
    python .setup_work/hf-retry-resume.py download facebook/dinov2-large --max-workers 1 2>&1 | tee -a logs/hf-dinov2-direct.log
    DINO_EXIT=${PIPESTATUS[0]}
    echo "DINO_DOWNLOAD_EXIT=$DINO_EXIT attempt=$attempt"
    if [ "$DINO_EXIT" = 0 ]; then break; fi
    sleep $((attempt * 20))
    attempt=$((attempt+1))
  done
  if [ "$DINO_EXIT" != 0 ]; then
    echo "NOTE: dinov2 pre-download failed; will still try smoke in case cached/partial"
  fi
  du -sh "$HF_HUB_CACHE"/models--briaai--RMBG-1.4 "$HF_HUB_CACHE"/models--facebook--dinov2-large 2>/dev/null || true
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo "=== smoke ==="
  python .setup_work/smoke.py 2>&1 | tee logs/smoke-zoo-direct.log
  SMOKE=${PIPESTATUS[0]}
  echo "SMOKE_EXIT=$SMOKE"
  find demo_outputs -type f 2>/dev/null | head -80 || true
  python .setup_work/verify-outputs.py 2>&1 | tee logs/verify-outputs-direct.log || true
  echo "DIRECT_SMOKE_EXIT=$SMOKE"
  echo "END $(date '+%Y-%m-%d %H:%M:%S %z')"
  exit "$SMOKE"
} >"$LOG" 2>&1
echo LOG=$LOG
tail -20 "$LOG"