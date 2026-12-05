#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$HOME/.kimi-code/bin:$PATH"
export TZ=Asia/Shanghai
export HF_HOME=/home/felix/hf-cache
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true
TARGET=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup
PROMPT_SRC=/mnt/c/Users/felix/AppData/Local/Temp/mocap_v2_codex_prompt3.txt
STAMP=$(date '+%Y%m%d-%H%M%S')
LOG="$EXP/logs/codex_resume_${STAMP}.log"
LAST="$EXP/logs/codex_resume_last_message_${STAMP}.txt"
PROMPT_COPY="$EXP/prompts/codex_resume_prompt_${STAMP}.txt"
mkdir -p "$EXP"/{logs,prompts,delivery}
cp "$PROMPT_SRC" "$PROMPT_COPY"
PROMPT=$(cat "$PROMPT_COPY")
{
  echo "BEGIN resume $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "codex: $(command -v codex)"
  codex --version
  echo "HEAD: $(git -C "$TARGET" rev-parse HEAD)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
  echo "--- codex ---"
  START=$(date +%s)
  codex exec -s danger-full-access -C "$TARGET" --color never -o "$LAST" "$PROMPT" < /dev/null
  CODE=$?
  END=$(date +%s)
  echo "CODEX_PROCESS_EXIT=$CODE"
  echo "elapsed_seconds=$((END-START))"
  echo "END resume $(date '+%Y-%m-%d %H:%M:%S %z')"
} >"$LOG" 2>&1
echo "LOG=$LOG"
grep -n CODEX_PROCESS_EXIT "$LOG" | tail -1
tail -n 30 "$LOG"