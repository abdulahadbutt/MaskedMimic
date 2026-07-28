#!/usr/bin/env bash
# Timestamped host/GPU memory trace, safe to run in the background before a training job.
# Usage: nohup bash scripts/memwatch.sh > /tmp/memwatch.log 2>&1 &
INTERVAL="${1:-5}"
while true; do
    echo "===== $(date '+%Y-%m-%d %H:%M:%S') ====="
    free -h | grep -E "Mem|Swap"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
    ps -eo rss,pid,ppid,cmd --sort=-rss | head -8
    echo
    sleep "$INTERVAL"
done
