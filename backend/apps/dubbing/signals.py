import os

from django.utils import timezone

from celery.signals import worker_ready


@worker_ready.connect
def mark_interrupted_jobs(**_kwargs):
    """A GPU worker that (re)starts runs nothing yet, so a job still marked running was cut off by a restart, a crash
    or a reboot: mark it failed so the user can resume it. Only the GPU worker does this (DUBBING_GPU_WORKER=1) -
    the default worker in Docker restarting must not touch jobs that the GPU worker is running."""
    if os.environ.get("DUBBING_GPU_WORKER") != "1":
        return
    from .models import Job, JobStep

    running = Job.objects.filter(state=Job.State.RUNNING)
    JobStep.objects.filter(job__in=running, state=JobStep.State.RUNNING).update(
        state=JobStep.State.FAILED, error="interrupted (worker restart)", finished_at=timezone.now()
    )
    running.update(
        state=Job.State.FAILED, error="interrupted (GPU worker restart) - resume the job", finished_at=timezone.now()
    )
