#!/usr/bin/env bash
# Stops the training watchdog (if running) and any training process it may have left
# behind, in one shot.
#
# Usage: bash scripts/stop_training.sh

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

WATCHDOG_PID=$(pgrep -f "scripts/train_watchdog.sh" | head -1)

if [ -n "$WATCHDOG_PID" ]; then
    log "Stopping watchdog (pid $WATCHDOG_PID)..."
    kill -TERM "$WATCHDOG_PID"
    for _ in $(seq 20); do
        kill -0 "$WATCHDOG_PID" 2>/dev/null || break
        sleep 1
    done
    if kill -0 "$WATCHDOG_PID" 2>/dev/null; then
        log "Watchdog still alive after 20s, force killing"
        kill -KILL "$WATCHDOG_PID" 2>/dev/null
    fi
else
    log "No watchdog process found."
fi

# Belt-and-suspenders: make sure no training process survives either way (e.g. watchdog
# already died on its own, or training was launched without the watchdog).
if pgrep -f "train_agent.py" > /dev/null 2>&1; then
    log "Killing remaining python processes (pkill -9 python)"
    pkill -9 python
fi

log "Done."
