#!/usr/bin/env bash
# The dubbing GPU worker: runs on the GPU HOST, outside Docker, because the pipeline steps use the model
# environments in DUBBING_BENCH_DIR (~/stt_bench/envs/*) and the GPU directly. It serves only the `gpu` queue with
# concurrency 1 (one job at a time on the one GPU) and talks to the stack through 127.0.0.1:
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
export DUBBING_GPU_WORKER=1
export POSTGRES_HOST=127.0.0.1 POSTGRES_PORT="${HOST_DB_PORT:-15432}"
export REDIS_HOST=127.0.0.1 REDIS_PORT="${HOST_REDIS_PORT:-16379}"
export DJANGO_MINIO_ENDPOINT="http://127.0.0.1:${MINIO_PORT:-9000}"
export DUBBING_SCRIPTS_DIR="$PWD/gpu/scripts"
cd backend
if [ "${1:-}" = "cleanup" ]; then
  if [ "${2:-}" = "delete" ]; then
    exec uv run python manage.py dubbing_cleanup --delete
  fi
  exec uv run python manage.py dubbing_cleanup
fi
exec uv run celery -A config worker -Q "${DUBBING_GPU_QUEUE:-gpu}" -c 1 -n "gpu@%h" --loglevel=INFO
