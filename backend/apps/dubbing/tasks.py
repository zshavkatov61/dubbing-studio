from django.conf import settings

from celery import shared_task

from .models import Job
from .runner import Runner

# Long videos: Demucs + STT + diarization take minutes, translation with reasoning up to ~2 h per language, voicing
# ~10 min per language for a 50-min episode. The global 3 h Celery limit (config/celery.py) is too short.
JOB_TIME_LIMIT = 20 * 60 * 60


@shared_task(name="dubbing.run_job", time_limit=JOB_TIME_LIMIT + 300, soft_time_limit=JOB_TIME_LIMIT)
def run_job(job_id: int) -> str:
    """Runs on the GPU host worker (queue settings.DUBBING_GPU_QUEUE, concurrency 1: one job at a time)."""
    job = Job.objects.get(pk=job_id)
    if job.state != Job.State.QUEUED:  # cancelled while waiting in the queue
        return job.state
    return Runner(job).run()


def enqueue(job: Job) -> None:
    result = run_job.apply_async(args=[job.pk], queue=settings.DUBBING_GPU_QUEUE)
    Job.objects.filter(pk=job.pk).update(task_id=result.id)
