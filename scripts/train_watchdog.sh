#!/usr/bin/env bash
# Supervises a training script, restarting it if host RAM crosses a threshold.
#
# Safety net for the NCCL host-memory growth on multi-GPU setups without NVLink/RDMA
# (see BaseAgentConfig.distributed_sync_every_n_epochs) - training now batches and
# throttles the leaking collective calls, but any leak, however slow, eventually matters
# on an unbounded run. On restart, train_agent.py auto-detects last.ckpt in the
# experiment's save directory and resumes from it (see detect_checkpoint_mode() in
# protomotions/train_agent.py) - no special flag needed, just re-running the same command.
#
# Usage:
#   nohup bash scripts/train_watchdog.sh [path-to-train-script] > /tmp/train_watchdog.log 2>&1 &
#   RESTART_DELAY=120 nohup bash scripts/train_watchdog.sh > results/logs/train_watchdog.log 2>&1 &
#   nohup bash scripts/train_watchdog.sh > results/logs/train_watchdog.log 2>&1 &
# 
#   tail -f /tmp/train_watchdog.log
#
# Tunables (env vars):
#   MEM_THRESHOLD_PCT  - restart once used RAM crosses this % of total (default 75)
#   CHECK_INTERVAL     - seconds between memory checks (default 30)
#   RESTART_DELAY      - seconds to wait before relaunching (default 60)

set -uo pipefail

TRAIN_SCRIPT="${1:-train.sh}"
MEM_THRESHOLD_PCT="${MEM_THRESHOLD_PCT:-75}"
CHECK_INTERVAL="${CHECK_INTERVAL:-30}"
RESTART_DELAY="${RESTART_DELAY:-60}"

TRAIN_PID=""

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

stop_training() {
    [ -z "$TRAIN_PID" ] && return
    kill -0 "$TRAIN_PID" 2>/dev/null || return
    log "Killing all python processes (pkill -9 python)"
    pkill -9 python
}

on_watchdog_exit() {
    log "Watchdog exiting, stopping supervised training..."
    stop_training
    exit 0
}
trap on_watchdog_exit INT TERM

while true; do
    log "Launching: bash $TRAIN_SCRIPT"
    bash "$TRAIN_SCRIPT" &
    TRAIN_PID=$!

    while kill -0 "$TRAIN_PID" 2>/dev/null; do
        read -r total used <<< "$(free -m | awk '/^Mem:/{print $2, $3}')"
        used_pct=$(( 100 * used / total ))

        if (( used_pct >= MEM_THRESHOLD_PCT )); then
            log "Host RAM at ${used_pct}% (threshold ${MEM_THRESHOLD_PCT}%) - restarting training from checkpoint"
            stop_training
            break
        fi

        sleep "$CHECK_INTERVAL"
    done

    wait "$TRAIN_PID" 2>/dev/null
    log "Training process ended. Restarting in ${RESTART_DELAY}s (will resume from last.ckpt if present)..."
    sleep "$RESTART_DELAY"
done
