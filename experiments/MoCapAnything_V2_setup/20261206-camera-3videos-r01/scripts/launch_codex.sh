#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.kimi-code/bin:$PATH"
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
mkdir -p "$EXP/logs/codex"
cd "$EXP"
# Build prompt from brief file
PROMPT=$(cat "$EXP/scripts/CODEX_BRIEF.md")
# Append absolute note
PROMPT="$PROMPT

Additional absolute paths confirmed at launch:
- Blender wrapper target: /mnt/c/Program Files/Blender Foundation/Blender 4.5/blender.exe
- Candidate base FBX: dancingbox/provided_models/Universal Base Characters[Standard]/Base Characters/Unity/Superhero_Male_FullBody.fbx (COPY into experiment rig/original; do not modify source)
- Motion candidate / 22-joint naming evidence: experiments/Box2Unimate_A/.../outputs/animated/Box2Unimate_A_dense_seed42.fbx (READ ONLY copy into rig/original if used as motion; label appropriately)
- CesiumMan.glb also available but prefer 22-joint Superhero/Box2Unimate path with RIG_AUDIT
- HF proxy 7890; HF_HOME env .mocap-hf
- Prior successful demo outputs under 20261205-full-setup-5060-r03 prove GPU path works for short clips

Write status continuously under logs/. When blocked on Master-only decision (other than authorized 5090 fallback after documented 5060 OOM), stop and write BLOCKED.md."

nohup codex exec -s danger-full-access "$PROMPT" > "$EXP/logs/codex/codex_exec.log" 2>&1 &
echo CODEX_PID=$!
echo "$CODEX_PID" > "$EXP/logs/codex/codex.pid"
sleep 2
head -30 "$EXP/logs/codex/codex_exec.log" || true
ps -p "$(cat "$EXP/logs/codex/codex.pid")" -o pid,etime,cmd || true
