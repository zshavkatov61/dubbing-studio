#!/usr/bin/env bash
# The dubbing GPU worker: runs on the GPU HOST, outside Docker, because the pipeline steps use the model
# environments in DUBBING_BENCH_DIR (~/stt_bench/envs/*) and the GPU directly. It serves only the `gpu` queue,
# DUBBING_PARALLEL_JOBS jobs at once (default 2; their steps share the GPU memory / CPU through a ledger, and the
# LLM key's 8 request slots, so they never overload anything) and talks to the stack through 127.0.0.1:
#   Postgres  HOST_DB_PORT (15432)   Redis  HOST_REDIS_PORT (16379)   MinIO  MINIO_PORT (9000)
# Usage: scripts/gpu_worker.sh            (foreground; run it in tmux or as a systemd --user service)
#        scripts/gpu_worker.sh cleanup [delete]   (work folders of deleted jobs: list, or delete them)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] || { echo ".env not found - run make init / set up the server first (docs/dubbing.md)"; exit 1; }
set -a
# shellcheck disable=SC1091
. ./.env
set +a
# One GPU worker per host: the lock is held by this process (and the worker it becomes, via exec) for its whole
# life, so a second `make gpu-worker` or a cron start while one runs exits instead of running jobs side by side.
if [ "${1:-}" != "cleanup" ]; then
  exec 8>"/tmp/dubbing-gpu-worker-run-$(id -u).lock"
  if ! flock -n 8; then
    echo "A GPU worker is already running (pgrep -af 'celery -A config worker -Q gpu'); restart it with: make gpu-restart"
    exit 1
  fi
fi
export DUBBING_GPU_WORKER=1
export POSTGRES_HOST=127.0.0.1 POSTGRES_PORT="${HOST_DB_PORT:-15432}"
export REDIS_HOST=127.0.0.1 REDIS_PORT="${HOST_REDIS_PORT:-16379}"
export DJANGO_MINIO_ENDPOINT="http://127.0.0.1:${MINIO_PORT:-9000}"
export DUBBING_SCRIPTS_DIR="$PWD/gpu/scripts"
# uv: from PATH, else the copy that ships with the model environments (the GPU server has no system-wide uv).
UV="$(command -v uv || true)"
[ -n "$UV" ] || UV="${DUBBING_BENCH_DIR:-$HOME/stt_bench}/bin/uv"
[ -x "$UV" ] || { echo "uv not found (PATH or \$DUBBING_BENCH_DIR/bin/uv)"; exit 1; }
# The backend's Python (as in the Docker image): requires-python is ">=3.13", so without a pin uv picks the newest
# CPython, for which some wheels (psycopg-binary) do not exist yet.
export UV_PYTHON="${UV_PYTHON:-3.13}"
cd backend
# Install the backend into backend/.venv (no dev tools). django-stdimage is built from git and needs `msgfmt`
# (gettext); the GPU host has no sudo, so a user-space copy can sit in $DUBBING_BENCH_DIR/syslibs/root
# (apt-get download gettext && dpkg -x gettext_*.deb $DUBBING_BENCH_DIR/syslibs/root, docs/dubbing.md).
# Only this install step sees it: the pipeline steps keep the system libraries.
SYS="${DUBBING_BENCH_DIR:-$HOME/stt_bench}/syslibs/root"
if ! command -v msgfmt >/dev/null && [ -x "$SYS/usr/bin/msgfmt" ]; then
  PATH="$SYS/usr/bin:$PATH" LD_LIBRARY_PATH="$SYS/usr/lib/x86_64-linux-gnu" "$UV" sync --frozen --no-dev
else
  "$UV" sync --frozen --no-dev
fi
if [ "${1:-}" = "cleanup" ]; then
  if [ "${2:-}" = "delete" ]; then
    exec "$UV" run --no-sync python manage.py dubbing_cleanup --delete
  fi
  exec "$UV" run --no-sync python manage.py dubbing_cleanup
fi
# -O fair: a job message goes to a free process only (none waits behind a long job in a busy one).
exec "$UV" run --no-sync celery -A config worker -Q "${DUBBING_GPU_QUEUE:-gpu}" -c "${DUBBING_PARALLEL_JOBS:-2}" \
  -O fair --prefetch-multiplier 1 -n "gpu@%h" --loglevel=INFO
