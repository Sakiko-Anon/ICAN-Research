#!/usr/bin/env bash
set -u
export TZ=Asia/Shanghai
# Codex API unreachable (smoke2 EXIT=1, probe timeout). Use existing Codex-written helpers.
# Dead proxy 127.0.0.1:10808 previously broke HF; unset proxies for authorized official downloads.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true

T=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup
STAMP=$(date '+%Y%m%d-%H%M%S')
LOG=$EXP/logs/direct_smoke_${STAMP}.log
mkdir -p "$EXP/logs" "$T/logs"
cd "$T"

{
  echo "BEGIN direct_smoke $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "REASON: Codex smoke2 CODEX_PROCESS_EXIT=1 (workspace routing discovery timed out); Codex probe timeout; Kimi -p failed. Running existing .setup_work helpers without Coding Agent API."
  echo "PROXIES: unset HTTP(S)_PROXY ALL_PROXY for this run. Historical failures used dead 127.0.0.1:10808."
  source .setup_work/runtime.sh
  # Reuse conda-local HF cache that already holds incomplete RMBG; avoid duplicating into hf-cache blindly.
  export HF_HOME="$CONDA_PREFIX/.mocap-hf"
  export HF_HUB_CACHE="$CONDA_PREFIX/.mocap-hf/hub"
  export HF_XET_CACHE="$CONDA_PREFIX/.mocap-hf/xet"
  mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
  echo "HF_HOME=$HF_HOME"
  echo "python=$(which python); $(python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)')"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo "=== download RMBG-1.4 ==="
  set -o pipefail
  python .setup_work/hf-retry-resume.py download briaai/RMBG-1.4 --local-dir-use-symlinks False 2>&1 | tee logs/hf-rmbg-direct.log
  echo "RMBG_DOWNLOAD_EXIT=${PIPESTATUS[0]}"
  echo "=== download dinov2-large ==="
  python .setup_work/hf-retry-resume.py download facebook/dinov2-large 2>&1 | tee logs/hf-dinov2-direct.log
  echo "DINO_DOWNLOAD_EXIT=${PIPESTATUS[0]}"
  du -sh "$HF_HUB_CACHE"/models--briaai--RMBG-1.4 "$HF_HUB_CACHE"/models--facebook--dinov2-large 2>/dev/null || true
  if [ "${RMBG_DOWNLOAD_EXIT:-1}" != 0 ]; then
    echo "STOP: RMBG download failed; not starting smoke"
    echo "DIRECT_SMOKE_EXIT=rmbg_failed"
    echo "END direct_smoke $(date '+%Y-%m-%d %H:%M:%S %z')"
    exit 3
  fi
  echo "=== smoke zoo ==="
  set -o pipefail
  python .setup_work/smoke.py 2>&1 | tee logs/smoke-zoo-direct.log
  SMOKE=${PIPESTATUS[0]}
  echo "SMOKE_EXIT=$SMOKE"
  echo "=== outputs ==="
  find demo_outputs -type f 2>/dev/null | head -50 || true
  python .setup_work/verify-outputs.py 2>&1 | tee logs/verify-outputs-direct.log || true
  echo "DIRECT_SMOKE_EXIT=$SMOKE"
  echo "END direct_smoke $(date '+%Y-%m-%d %H:%M:%S %z')"
  exit "$SMOKE"
} >"$LOG" 2>&1

echo "LOG=$LOG EXIT=$?"
tail -40 "$LOG"