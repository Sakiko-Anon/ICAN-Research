#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$HOME/.kimi-code/bin:$PATH"
export TZ=Asia/Shanghai
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export HF_HOME=/home/felix/hf-cache
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

TARGET=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup
PROMPT_SRC=/mnt/c/Users/felix/AppData/Local/Temp/mocap_v2_codex_prompt_smoke2.txt
STAMP=$(date '+%Y%m%d-%H%M%S')
LOG="$EXP/logs/codex_smoke2_${STAMP}.log"
LAST="$EXP/logs/codex_smoke2_last_message_${STAMP}.txt"
PROMPT_COPY="$EXP/prompts/codex_smoke2_prompt_${STAMP}.txt"
CMDFILE="$EXP/logs/codex_smoke2_command_${STAMP}.txt"
mkdir -p "$EXP"/{logs,prompts,delivery}
cp "$PROMPT_SRC" "$PROMPT_COPY"
PROMPT=$(cat "$PROMPT_COPY")

# Precise guard: only real codex-cli exec processes
if ps -u felix -o cmd= | grep -E '(^|/)codex( |$)|/bin/codex ' | grep -v grep | grep -q ' exec '; then
  echo "ABORT: another real codex exec already running" | tee "$LOG"
  ps -u felix -o pid,cmd | grep -E 'codex' | grep -v grep | tee -a "$LOG"
  exit 2
fi

{
  echo "BEGIN smoke2 $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "resolved codex: $(command -v codex) -> $(realpath "$(command -v codex)")"
  codex --version
  echo "target: $TARGET"
  echo "HEAD: $(git -C "$TARGET" rev-parse HEAD)"
  echo "sandbox: danger-full-access"
  echo "proxies unset for this runner"
  echo "note: previous abort 105311 was false positive from loose pgrep"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
  printf '%s\n' "codex exec -s danger-full-access -C $TARGET --color never -o $LAST <prompt $PROMPT_COPY>" > "$CMDFILE"
  echo "--- codex ---"
  START=$(date +%s)
  codex exec -s danger-full-access -C "$TARGET" --color never -o "$LAST" "$PROMPT" < /dev/null
  CODE=$?
  END=$(date +%s)
  echo "CODEX_PROCESS_EXIT=$CODE"
  echo "elapsed_seconds=$((END-START))"
  echo "END smoke2 $(date '+%Y-%m-%d %H:%M:%S %z')"
} >"$LOG" 2>&1

echo "LOG=$LOG"
echo "LAST=$LAST"
grep -n CODEX_PROCESS_EXIT "$LOG" | tail -1 || true
tail -n 30 "$LOG"