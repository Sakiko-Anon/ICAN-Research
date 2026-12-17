#!/usr/bin/env bash
set -eo pipefail
export PATH="$HOME/.local/bin:$HOME/.kimi-code/bin:$PATH"
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
cd "$EXP"
PROMPT_FILE="$EXP/scripts/CODEX_BRIEF.md"
LOG="$EXP/logs/codex/codex_exec.log"
mkdir -p "$EXP/logs/codex"
nohup codex exec -s danger-full-access "$(cat "$PROMPT_FILE")" > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$EXP/logs/codex/codex.pid"
echo STARTED_PID=$PID
sleep 5
ps -p "$PID" -o pid,etime,cmd || echo DEAD
wc -c "$LOG" || true
head -60 "$LOG" || true
