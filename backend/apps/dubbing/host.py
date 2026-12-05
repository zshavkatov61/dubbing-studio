"""Disk space of the GPU host and the size of every job's data, for the studio page.

The GPU worker runs on the host (outside Docker), so only it can see the disk: a thread in its main process
(started on worker_ready, signals.py) measures the disk holding DUBBING_BENCH_DIR every DUBBING_HOST_REPORT_S and
puts the numbers in the shared cache (Redis, the same for the web app in Docker); the studio pages get them over the
WebSocket (realtime.notify_host) or GET /api/v1/dubbing/host/. MinIO's volume sits on the same disk on our server.

A job's data: its work folder on the host (Job.work_bytes: the downloaded video, stems, voiced lines, mixes),
its results in the storage (JobOutput.size) and the uploaded original (Job.source_bytes). work_bytes is measured by
the runner after every step and refreshed by the monitor every DUBBING_HOST_JOBS_EVERY reports.
"""

import os
import shutil
import threading
import time
from pathlib import Path

from django.conf import settings
from django.core.cache import cache
from django.db import connection

import structlog

log = structlog.get_logger(__name__)

CACHE_KEY = "dubbing:host"
ORPHANS_KEY = "dubbing:host:orphans"  # bytes in work folders of deleted jobs (make gpu-cleanup delete frees them)
STALE_S = 600  # older numbers mean the GPU worker is not running: the page shows nothing rather than old figures


def dir_bytes(path) -> int:
    """Bytes of the files under `path` (symlinks not followed); 0 if it does not exist."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:  # removed while walking (a step cleaning up)
                continue
            total += st.st_size
    return total


def studio_bytes() -> int:
    """What the studio's jobs keep: work folders on the host, results and uploaded originals in the storage."""
    from django.db.models import Sum

    from .models import Job, JobOutput

    jobs = Job.objects.aggregate(w=Sum("work_bytes"), s=Sum("source_bytes"))
    outs = JobOutput.objects.aggregate(o=Sum("size"))
    return (jobs["w"] or 0) + (jobs["s"] or 0) + (outs["o"] or 0)


def disk_stats() -> dict:
    bench = Path(settings.DUBBING_BENCH_DIR).expanduser()
    du = shutil.disk_usage(bench if bench.exists() else Path.home())
    return {
        "total": du.total,
        "used": du.used,
        "free": du.free,
        "studio": studio_bytes(),
        "orphans": cache.get(ORPHANS_KEY) or 0,
        # the fetch step refuses to start under DUBBING_MIN_FREE_GB: warn at twice that
        "low": du.free < 2 * settings.DUBBING_MIN_FREE_GB * 2**30,
        "at": time.time(),
    }


def current() -> dict | None:
    stats = cache.get(CACHE_KEY)
    if not stats or time.time() - stats.get("at", 0) > STALE_S:
        return None
    return stats


def publish() -> dict:
    """Measure, store and push the disk numbers when they moved (or every few minutes as a heartbeat)."""
    from .realtime import notify_host

    stats = disk_stats()
    old = cache.get(CACHE_KEY) or {}
    cache.set(CACHE_KEY, stats, timeout=STALE_S * 2)
    if abs(stats["free"] - old.get("free", -(2**60))) >= 50 * 2**20 or stats["at"] - old.get("pushed", 0) > 300:
        stats["pushed"] = stats["at"]
        cache.set(CACHE_KEY, stats, timeout=STALE_S * 2)
        notify_host(stats)
    return stats


def refresh_jobs() -> int:
    """Re-measure every job's work folder (a cleanup or a manual removal changes it); returns jobs updated."""
    from .models import Job
    from .realtime import notify

    changed, known = 0, set()
    for job in Job.objects.exclude(work_dir=""):
        known.add(Path(job.work_dir).name)
        size = dir_bytes(job.work_dir) if Path(job.work_dir).exists() else 0
        if job.work_bytes is None or abs(size - job.work_bytes) > 2**20:
            Job.objects.filter(pk=job.pk).update(work_bytes=size)
            job.work_bytes = size
            notify(job)
            changed += 1
    runs = Path(settings.DUBBING_BENCH_DIR).expanduser() / "runs"
    orphans = sum(dir_bytes(d) for d in runs.glob("studio_*") if d.is_dir() and d.name not in known)
    cache.set(ORPHANS_KEY, orphans, timeout=None)
    return changed


def _loop(stop: threading.Event):
    n = 0
    while not stop.is_set():
        try:
            if n % max(1, settings.DUBBING_HOST_JOBS_EVERY) == 0:
                refresh_jobs()  # first: the report below then carries fresh leftovers
            publish()
        except Exception as e:  # Redis or Postgres restarting: try again next round
            log.warning("dubbing_host_report_failed", error=str(e)[:300])
            connection.close()
        n += 1
        stop.wait(settings.DUBBING_HOST_REPORT_S)


_started = threading.Event()


def start_monitor() -> threading.Event | None:
    """Start the reporting thread once per process (the GPU worker's main process)."""
    if _started.is_set():
        return None
    _started.set()
    stop = threading.Event()
    threading.Thread(target=_loop, args=(stop,), name="dubbing-host-monitor", daemon=True).start()
    log.info("dubbing_host_monitor_started", every_s=settings.DUBBING_HOST_REPORT_S)
    return stop
