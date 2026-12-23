"""Versions of a job: the same video redone another way next to the original, which stays as it is.
Today one kind: by the video's YouTube captions (the lines' text from the captions instead of our recognition)."""

from django.db import transaction

from .models import Job
from .realtime import notify


def captions_child(job: Job) -> Job | None:
    """The job's version by the YouTube captions, if there is one (uses prefetched versions when present)."""
    kids = [v for v in job.versions.all() if v.use_captions]
    return max(kids, key=lambda v: v.created_at) if kids else None


def make_captions_version(job: Job, owner=None) -> Job:
    """A new job with the lines' text from the video's YouTube captions, next to `job`. On the GPU host it takes over
    the original's work (runner.seed_from_parent: audio, recognition timings, speakers, cast), so only translation,
    voicing and the mix run again. Queued when the surrounding transaction commits."""
    from .runner import ensure_steps  # here: the runner makes versions too
    from .tasks import enqueue

    with transaction.atomic():
        new = Job.objects.create(
            owner=owner or job.owner,
            title=job.title,
            source_url=job.source_url,
            src_lang=job.src_lang,
            target_langs=job.target_langs,
            lang_shares=job.lang_shares,
            use_captions=True,
            parent=job,
        )
        ensure_steps(new)
        transaction.on_commit(lambda: (enqueue(new), notify(new)))
    return new
