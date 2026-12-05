#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$HOME/.kimi-code/bin:$PATH"
export TZ=Asia/Shanghai
export HF_HOME=/home/felix/hf-cache
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

TARGET=/mnt/d/Projects/SSH/ican/MoCapAnything_V2
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup
PROMPT_SRC=/mnt/c/Users/felix/AppData/Local/Temp/mocap_v2_codex_prompt2.txt
STAMP=$(date '+%Y%m%d-%H%M%S')
LOG="$EXP/logs/codex_setup_${STAMP}.log"
LAST="$EXP/logs/codex_setup_last_message_${STAMP}.txt"
CMDFILE="$EXP/logs/codex_setup_command_${STAMP}.txt"
PROMPT_COPY="$EXP/prompts/codex_setup_prompt_${STAMP}.txt"

mkdir -p "$EXP"/{logs,scripts,reports,prompts,delivery} "$TARGET/logs" "$TARGET/setup_docs"
cp "$PROMPT_SRC" "$PROMPT_COPY"
PROMPT=$(cat "$PROMPT_COPY")

{
  echo "BEGIN mocapanything-v2-setup $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "resolved codex: $(command -v codex) -> $(realpath "$(command -v codex)")"
  codex --version
  echo "target: $TARGET"
  echo "HEAD: $(git -C "$TARGET" rev-parse HEAD)"
  echo "remote: $(git -C "$TARGET" remote get-url origin)"
  echo "sandbox: danger-full-access"
  echo "forbidden flags not used: --dangerously-bypass-approvals-and-sandbox --yolo --auto"
  echo "--- nvidia-smi before ---"
  nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv || true
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
  echo "command: codex exec -s danger-full-access -C $TARGET --color never -o $LAST <prompt>"
  printf '%s\n' "codex exec -s danger-full-access -C $TARGET --color never -o $LAST <prompt file $PROMPT_COPY>" > "$CMDFILE"
  echo "--- codex output ---"
  START=$(date +%s)
  codex exec -s danger-full-access -C "$TARGET" --color never -o "$LAST" "$PROMPT" < /dev/null
  CODE=$?
  END=$(date +%s)
  echo "--- codex finished ---"
  echo "CODEX_PROCESS_EXIT=$CODE"
  echo "elapsed_seconds=$((END-START))"
  echo "END mocapanything-v2-setup $(date '+%Y-%m-%d %H:%M:%S %z')"
} >"$LOG" 2>&1

echo "LOG=$LOG"
echo "LAST=$LAST"
grep -n 'CODEX_PROCESS_EXIT=' "$LOG" | tail -1 || true
tail -n 40 "$LOG"