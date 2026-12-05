#!/usr/bin/env bash
set -u
export TZ=Asia/Shanghai
# Dead proxy 10808 caused ProxyError earlier. Direct HF is intermittent for huggingface_hub.
# Working local proxy 127.0.0.1:7890 returns HTTP 200 to huggingface.co; use it for authorized official HF downloads only.
unset ALL_PROXY all_proxy || true
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890

T=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup
STAMP=$(date '+%Y%m%d-%H%M%S')
LOG=$EXP/logs/direct_smoke_proxy7890_${STAMP}.log
cd "$T"
{
  echo "BEGIN proxy7890_smoke $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "PROXY_POLICY: use working 127.0.0.1:7890 for official HF only; avoid historically-dead 10808; no unofficial mirrors."
  curl -sS -o /dev/null -w 'pre_hf=%{http_code} t=%{time_total}\n' --connect-timeout 10 https://huggingface.co || echo pre_hf_fail
  source .setup_work/runtime.sh
  # runtime may unset things; re-apply proxy after
  export HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890 http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
  unset ALL_PROXY all_proxy || true
  export HF_HOME="$CONDA_PREFIX/.mocap-hf"
  export HF_HUB_CACHE="$CONDA_PREFIX/.mocap-hf/hub"
  export HF_XET_CACHE="$CONDA_PREFIX/.mocap-hf/xet"
  mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
  # remove zero-byte incomplete that blocks?
  find "$HF_HUB_CACHE/models--briaai--RMBG-1.4" -name '*.incomplete' -size 0 -print -delete 2>/dev/null || true
  set -o pipefail
  echo "=== RMBG ==="
  python .setup_work/hf-retry-resume.py download briaai/RMBG-1.4 --max-workers 1 2>&1 | tee logs/hf-rmbg-proxy7890.log
  echo "RMBG_EXIT=${PIPESTATUS[0]}"
  echo "=== DINOv2 ==="
  python .setup_work/hf-retry-resume.py download facebook/dinov2-large --max-workers 1 2>&1 | tee logs/hf-dinov2-proxy7890.log
  echo "DINO_EXIT=${PIPESTATUS[0]}"
  python3 - <<'PY'
from pathlib import Path
for name in ['models--briaai--RMBG-1.4','models--facebook--dinov2-large']:
    p=Path('/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf/hub')/name
    files=[f for f in p.rglob('*') if f.is_file()]
    total=sum(f.stat().st_size for f in files)
    incs=[f for f in files if f.name.endswith('.incomplete')]
    print(name, 'files', len(files), 'bytes', total, 'incomplete', len(incs))
PY
  if [ ! -s "$HF_HUB_CACHE/models--briaai--RMBG-1.4/blobs/"* ] 2>/dev/null; then
    # check largest blob
    largest=$(find "$HF_HUB_CACHE/models--briaai--RMBG-1.4" -type f ! -name '*.incomplete' -printf '%s\n' 2>/dev/null | sort -nr | head -1)
    echo "largest_rmbg_blob=${largest:-0}"
    if [ "${largest:-0}" -lt 1000000 ]; then
      echo "STOP: RMBG weights still too small"
      echo "DIRECT_SMOKE_EXIT=rmbg_incomplete"
      exit 3
    fi
  fi
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo "=== smoke ==="
  python .setup_work/smoke.py 2>&1 | tee logs/smoke-zoo-proxy7890.log
  SMOKE=${PIPESTATUS[0]}
  echo "SMOKE_EXIT=$SMOKE"
  find demo_outputs -type f 2>/dev/null | head -80
  python .setup_work/verify-outputs.py 2>&1 | tee logs/verify-outputs-proxy7890.log || true
  echo "DIRECT_SMOKE_EXIT=$SMOKE"
  echo "END $(date '+%Y-%m-%d %H:%M:%S %z')"
  exit "$SMOKE"
} >"$LOG" 2>&1
echo LOG=$LOG
tail -30 "$LOG"