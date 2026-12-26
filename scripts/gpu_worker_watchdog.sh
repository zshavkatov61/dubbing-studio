#!/usr/bin/env bash
# Keeps the dubbing GPU worker running without anyone watching: started by cron every minute and at boot
# (`make gpu-cron` installs the entries; user crontab, no sudo). If no GPU worker process is alive - after a reboot,
# a crash, an OOM kill - it starts one in the tmux session `gpuworker`. Jobs cut off by the restart are put back
# in the queue by the worker itself on start and by the watchdog task (backend/apps/dubbing/tasks.py).
# The same for the editor's worker (tmux session `editworker`, scripts/gpu_worker.sh edit): its requests wait in the
# editors' queues and are sent again when it starts (backend/apps/dubbing/editing.py).
set -uo pipefail
cd "$(dirname "$0")/.."
# The lock is for this check only, so tmux gets it closed (9>&-): the tmux server outlives the check and would hold
# it for good, and every later check would exit here (the old name /tmp/dubbing-gpu-worker-<uid>.lock may still be
# held by a tmux server an earlier version started).
exec 9>"/tmp/dubbing-gpu-watchdog-$(id -u).lock"
flock -n 9 || exit 0                                     # another check is running
QUEUE="$(grep -E '^DUBBING_GPU_QUEUE=' .env 2>/dev/null | cut -d= -f2)"
EDIT="$(grep -E '^DUBBING_EDIT_QUEUE=' .env 2>/dev/null | cut -d= -f2)"
command -v tmux >/dev/null || { echo "$(date -Is) tmux not found" >> gpu_worker_watchdog.log; exit 1; }
# the space after the queue's name: `-Q gpu ` is not `-Q gpu_other`
if ! pgrep -u "$(id -u)" -f "celery -A config worker -Q ${QUEUE:-gpu} " >/dev/null; then
  tmux kill-session -t gpuworker 9>&- 2>/dev/null || true
  tmux new-session -d -s gpuworker "./scripts/gpu_worker.sh >> gpu_worker.log 2>&1" 9>&-
  echo "$(date -Is) GPU worker was not running - started it" >> gpu_worker_watchdog.log
fi
if ! pgrep -u "$(id -u)" -f "celery -A config worker -Q ${EDIT:-edit} " >/dev/null; then
  tmux kill-session -t editworker 9>&- 2>/dev/null || true
  tmux new-session -d -s editworker "./scripts/gpu_worker.sh edit >> edit_worker.log 2>&1" 9>&-
  echo "$(date -Is) the editor's worker was not running - started it" >> gpu_worker_watchdog.log
fi
