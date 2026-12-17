#!/bin/bash
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
date
ps -p 419 -o pid,etime,pcpu,pmem,cmd 2>/dev/null || ps -ef | grep video2pose2rot | grep -v grep
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "---infer tail---"
tail -30 "$EXP/logs/video01/infer.log"
echo "---outputs---"
find "$EXP/outputs/mav2_raw_video01" -type f 2>/dev/null | head -50
# check SETUP on exp dir
ls -la "$EXP/SETUP_REPORT.md" "$EXP/COMMANDS.md" "$EXP/TASK.md" 2>&1 | head
