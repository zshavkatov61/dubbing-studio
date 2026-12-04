import signal
from datetime import timedelta

from django.conf import settings
from django.db.models import Max
from django.utils import timezone

import structlog
from celery import shared_task

from .models import Job, JobStep
from .realtime import notify
from .runner import Runner

log = structlog.get_logger(__name__)

# Long videos: Demucs + STT + diarization take minutes, translation with reasoning up to ~2 h per language (longer
# when the job waits for the LLM server), voicing ~10 min per language. The global 3 h Celery limit is too short.
JOB_TIME_LIMIT = 36 * 60 * 60


@shared_task(name="dubbing.run_job", time_limit=JOB_TIME_LIMIT + 300, soft_time_limit=JOB_TIME_LIMIT)
def run_job(job_id: int) -> str:
    """Runs on the GPU host worker (queue settings.DUBBING_GPU_QUEUE; DUBBING_PARALLEL_JOBS jobs side by side, their
    steps share the GPU / CPU through resources.py)."""
    # Claim the job atomically: a second delivery of the same message (watchdog re-send) must not run it twice.
    if not Job.objects.filter(pk=job_id, state=Job.State.QUEUED).update(
        state=Job.State.RUNNING, updated_at=timezone.now()
    ):
        job = Job.objects.filter(pk=job_id).first()  # deleted, cancelled, or already taken by another delivery
        return job.state if job else "deleted"
    job = Job.objects.get(pk=job_id)
    runner = Runner(job)

    def on_term(signum, frame):  # make gpu-restart / deploy: stop the steps, hand the job to the next worker
        runner.request_stop()

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        return runner.run()
    finally:
        signal.signal(signal.SIGTERM, previous)


def enqueue(job: Job) -> None:
    result = run_job.apply_async(args=[job.pk], queue=settings.DUBBING_GPU_QUEUE)
    Job.objects.filter(pk=job.pk).update(task_id=result.id)


def requeue_interrupted(job: Job, reason: str) -> None:
    """Put a job whose worker died back in the queue (its finished steps are kept), at most DUBBING_AUTO_RESUMES
    times; after that it is marked failed so a broken job cannot loop forever."""
    JobStep.objects.filter(job=job, state=JobStep.State.RUNNING).update(
        state=JobStep.State.PENDING, error="", updated_at=timezone.now()
    )
    if job.auto_resumes >= settings.DUBBING_AUTO_RESUMES:
        Job.objects.filter(pk=job.pk).update(
            state=Job.State.FAILED,
            finished_at=timezone.now(),
            error=f"{reason}; resumed automatically {job.auto_resumes} times already - resume by hand",
        )
        log.warning("dubbing_job_gave_up", job=str(job.uid), reason=reason)
    else:
        Job.objects.filter(pk=job.pk).update(
            state=Job.State.QUEUED, auto_resumes=job.auto_resumes + 1, error="", cancel_requested=False
        )
        enqueue(job)
        log.warning("dubbing_job_requeued", job=str(job.uid), reason=reason, auto_resumes=job.auto_resumes + 1)
    job.refresh_from_db()
    notify(job)


def gpu_queue_length() -> int | None:
    """Messages waiting in the GPU queue (Redis list); None when it cannot be read."""
    try:
        with run_job.app.connection_for_read() as conn:
            return int(conn.default_channel.client.llen(settings.DUBBING_GPU_QUEUE))
    except Exception:
        return None


@shared_task(name="dubbing.watchdog")
def watchdog() -> dict:
    """Celery beat, every 2 min (default worker, in Docker): keeps jobs moving without anyone watching.
    - a running job whose heartbeat stopped (GPU worker died, host rebooted) goes back to the queue;
    - queued jobs whose queue message was lost (Redis flushed / restarted) are queued again when nothing runs."""
    now = timezone.now()
    stale_before = now - timedelta(minutes=settings.DUBBING_STALE_MIN)
    requeued = []
    for job in Job.objects.filter(state=Job.State.RUNNING).annotate(beat=Max("steps__updated_at")):
        last = max(filter(None, [job.beat, job.updated_at]))
        if last < stale_before:
            requeue_interrupted(job, f"no heartbeat since {timezone.localtime(last):%H:%M} (worker stopped?)")
            requeued.append(str(job.uid))
    lost = []
    running = Job.objects.filter(state=Job.State.RUNNING).count()
    if running < settings.DUBBING_PARALLEL_JOBS and gpu_queue_length() == 0:
        # the worker has a free place and nothing waits in the queue, yet a job is queued: its message was lost
        waiting = Job.objects.filter(state=Job.State.QUEUED, updated_at__lt=now - timedelta(minutes=5))
        for job in waiting.order_by("created_at")[:1]:  # one per round: the next one 2 min later if still needed
            Job.objects.filter(pk=job.pk).update(updated_at=now)
            enqueue(job)
            lost.append(str(job.uid))
            log.warning("dubbing_job_reenqueued", job=str(job.uid))
    return {"requeued": requeued, "reenqueued": lost}
