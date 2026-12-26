import os

from celery.signals import worker_ready


@worker_ready.connect
def requeue_interrupted_jobs(**_kwargs):
    """A GPU worker that (re)starts runs nothing yet, so a job still marked running was cut off by a restart, a crash
    or a reboot: put it back in the queue right away (the watchdog would do it within DUBBING_STALE_MIN anyway).
    Only the GPU worker does this (DUBBING_GPU_WORKER=1) - the default worker in Docker restarting must not touch
    jobs that the GPU worker is running."""
    if os.environ.get("DUBBING_EDIT_WORKER") == "1":  # the editor's worker: requests cut off by its restart
        from .editing import requeue_waiting

        requeue_waiting()
        return
    if os.environ.get("DUBBING_GPU_WORKER") != "1":
        return
    from . import host
    from .models import Job
    from .tasks import requeue_interrupted

    host.start_monitor()  # the disk numbers for the studio pages: only the host can see its disk

    for job in Job.objects.filter(state=Job.State.RUNNING):
        requeue_interrupted(job, "interrupted (GPU worker restarted)")
