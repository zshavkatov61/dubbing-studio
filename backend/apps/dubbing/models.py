from django.conf import settings
from django.db import models
from django.utils.translation import gettext_lazy as _

from common.models import TimestampMixin, UIDMixin

from .languages import SOURCE_LANGUAGES


def job_input_path(instance, filename):
    return f"dubbing/{instance.uid}/input/{filename}"


def job_output_path(instance, filename):
    return f"dubbing/{instance.job.uid}/{filename}"


def is_youtube_url(url: str) -> bool:
    """A YouTube video link (youtube.com / youtu.be): its captions can be fetched with the video."""
    from urllib.parse import urlparse

    host = (urlparse(url or "").hostname or "").lower()
    return host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com")


class Job(UIDMixin, TimestampMixin):
    """One video through the full dubbing cycle. The GPU worker runs it step by step (JobStep)."""

    class State(models.TextChoices):
        QUEUED = "queued", _("Queued")
        RUNNING = "running", _("Running")
        DONE = "done", _("Done")
        FAILED = "failed", _("Failed")
        CANCELLED = "cancelled", _("Cancelled")

    ACTIVE = (State.QUEUED, State.RUNNING)

    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="dubbing_jobs",
        verbose_name=_("Owner"),
    )
    title = models.CharField(_("Title"), max_length=300, blank=True)
    source_url = models.URLField(_("Video link"), max_length=1000, blank=True)
    source_file = models.FileField(_("Uploaded file"), upload_to=job_input_path, max_length=500, blank=True)
    src_lang = models.CharField(_("Source language"), max_length=5, choices=SOURCE_LANGUAGES)
    target_langs = models.JSONField(_("Target languages"), default=list)
    lang_shares = models.JSONField(
        _("Translation load by language, %"),
        default=dict,
        blank=True,
        help_text=_("Each target language's part of the LLM requests, 100 in all; empty: equal parts"),
    )
    state = models.CharField(_("State"), max_length=12, choices=State.choices, default=State.QUEUED, db_index=True)
    error = models.TextField(_("Error"), blank=True)
    cancel_requested = models.BooleanField(_("Cancel requested"), default=False)
    task_id = models.CharField(_("Celery task id"), max_length=64, blank=True)
    work_dir = models.CharField(_("Work folder on the GPU host"), max_length=500, blank=True)
    started_at = models.DateTimeField(_("Started"), null=True, blank=True)
    finished_at = models.DateTimeField(_("Finished"), null=True, blank=True)
    media_seconds = models.FloatField(_("Video length, s"), null=True, blank=True)
    work_bytes = models.BigIntegerField(
        _("Work files on the GPU host, bytes"), null=True, blank=True, help_text=_("Measured after every step")
    )
    source_bytes = models.BigIntegerField(_("Uploaded original in the storage, bytes"), null=True, blank=True)
    auto_resumes = models.PositiveSmallIntegerField(
        _("Automatic resumes"), default=0, help_text=_("Times the watchdog put the job back after its worker died")
    )
    use_captions = models.BooleanField(
        _("Text from the video's captions"),
        default=False,
        help_text=_("The lines' text comes from the site's captions (YouTube) instead of our speech recognition"),
    )
    captions_version = models.BooleanField(
        _("Also a version by the YouTube captions"),
        default=False,
        help_text=_(
            "When the job is done, a version with the lines' text from the video's YouTube captions is made next to it"
        ),
    )
    parent = models.ForeignKey(
        "self",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="versions",
        verbose_name=_("Version of"),
        help_text=_("The job this one redoes in another way; its work (audio, recognition, speakers) is reused"),
    )

    class Meta(TimestampMixin.Meta):
        verbose_name = _("Dubbing job")
        verbose_name_plural = _("Dubbing jobs")

    def __str__(self):
        return self.title or self.source_url or str(self.uid)

    def lang_share(self, lang: str) -> float:
        """The language's part of the job's LLM requests, %."""
        return self.lang_shares.get(lang) or 100 / max(1, len(self.target_langs))

    @property
    def is_active(self) -> bool:
        return self.state in self.ACTIVE

    @property
    def is_youtube(self) -> bool:
        return is_youtube_url(self.source_url)


class JobStep(TimestampMixin):
    class State(models.TextChoices):
        PENDING = "pending", _("Pending")
        RUNNING = "running", _("Running")
        DONE = "done", _("Done")
        FAILED = "failed", _("Failed")
        CANCELLED = "cancelled", _("Cancelled")

    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="steps", verbose_name=_("Job"))
    key = models.CharField(_("Key"), max_length=40)
    title = models.CharField(_("Title"), max_length=200)
    order = models.PositiveSmallIntegerField(_("Order"), default=0)
    state = models.CharField(_("State"), max_length=12, choices=State.choices, default=State.PENDING)
    started_at = models.DateTimeField(_("Started"), null=True, blank=True)
    finished_at = models.DateTimeField(_("Finished"), null=True, blank=True)
    error = models.TextField(_("Error"), blank=True)
    progress_done = models.PositiveIntegerField(_("Done"), null=True, blank=True)
    progress_total = models.PositiveIntegerField(_("Total"), null=True, blank=True)
    log_tail = models.TextField(_("Log tail"), blank=True)

    class Meta:
        ordering = ("job", "order")
        verbose_name = _("Job step")
        verbose_name_plural = _("Job steps")
        constraints = [models.UniqueConstraint(fields=("job", "key"), name="dubbing_step_unique_key")]

    def __str__(self):
        return f"{self.job_id}:{self.key}"


class JobOutput(TimestampMixin):
    class Kind(models.TextChoices):
        VIDEO = "video", _("Video")
        AUDIO = "audio", _("Audio")
        SUBTITLES = "subtitles", _("Subtitles")
        PAGE = "page", _("Translation table")

    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="outputs", verbose_name=_("Job"))
    lang = models.CharField(_("Language"), max_length=5, blank=True)
    kind = models.CharField(_("Kind"), max_length=12, choices=Kind.choices)
    file = models.FileField(_("File"), upload_to=job_output_path, max_length=500)
    size = models.BigIntegerField(_("Size, bytes"), default=0)

    class Meta(TimestampMixin.Meta):
        verbose_name = _("Job output")
        verbose_name_plural = _("Job outputs")

    def __str__(self):
        return self.file.name


class Editor(TimestampMixin):
    """One language of a finished job, open in the editor: what a person changed in the dub (other words, another
    character, another voice sample, a line moved or left as the original) and the state of the editor's files in the
    storage. The GPU host makes those files (gpu/scripts/dub_editor.py) and runs what the person asks for - voice
    these lines again, recognise or translate a stretch again, use that take, build the video - one request after
    another (editing.py)."""

    class State(models.TextChoices):
        NEW = "new", _("Not prepared")
        PREPARING = "preparing", _("Being prepared")
        READY = "ready", _("Ready")
        FAILED = "failed", _("Failed")

    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="editors", verbose_name=_("Job"))
    lang = models.CharField(_("Language"), max_length=5)
    state = models.CharField(_("State"), max_length=12, choices=State.choices, default=State.NEW)
    edits = models.JSONField(
        _("Changes"), default=dict, blank=True, help_text=_("What the person changed (gpu/scripts/dub_edits.py)")
    )
    revision = models.PositiveIntegerField(_("Revision of the changes"), default=0)
    version = models.PositiveIntegerField(
        _("Version of the files"), default=0, help_text=_("Grows every time the GPU host renews the editor's files")
    )
    dirty = models.BooleanField(
        _("Not in the video yet"),
        default=False,
        help_text=_("Something was changed or voiced again since the video was last built"),
    )
    queue = models.JSONField(
        _("Requests"), default=list, blank=True, help_text=_("Waiting and running requests to the GPU host, in order")
    )
    progress = models.TextField(_("Progress"), blank=True)
    error = models.TextField(_("Error"), blank=True)
    result = models.JSONField(
        _("Last result"),
        default=dict,
        blank=True,
        help_text=_("What the last request to the GPU host did: its steps and how many lines each changed"),
    )

    class Meta(TimestampMixin.Meta):
        verbose_name = _("Editor")
        verbose_name_plural = _("Editors")
        constraints = [models.UniqueConstraint(fields=("job", "lang"), name="dubbing_editor_unique_lang")]

    def __str__(self):
        return f"{self.job_id}:{self.lang}"

    @property
    def prefix(self) -> str:
        """Where the editor's files are in the storage (all languages of the job share the original sound)."""
        return f"dubbing/{self.job.uid}/editor/"

    @property
    def running(self) -> dict | None:
        """The request the GPU host is working on now."""
        return next((q for q in self.queue if q.get("running")), None)


class LLMUsage(TimestampMixin):
    """LLM requests and tokens of one job step (cast list, translation to one language). Kept when the job is deleted:
    the job's uid, title, owner and video length are copied here, so usage reports stay complete."""

    job = models.ForeignKey(Job, on_delete=models.SET_NULL, null=True, blank=True, related_name="llm_usage")
    job_uid = models.UUIDField(_("Job uid"), db_index=True)
    job_title = models.CharField(_("Job title"), max_length=300, blank=True)
    job_media_seconds = models.FloatField(_("Video length, s"), null=True, blank=True)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="llm_usage"
    )
    step = models.CharField(_("Step"), max_length=40)
    lang = models.CharField(_("Language"), max_length=5, blank=True)
    model = models.CharField(_("Model"), max_length=100, blank=True)
    requests = models.PositiveIntegerField(_("Requests"), default=0)
    prompt_tokens = models.PositiveBigIntegerField(_("Prompt tokens"), default=0)
    completion_tokens = models.PositiveBigIntegerField(_("Completion tokens"), default=0)
    reasoning_tokens = models.PositiveBigIntegerField(
        _("Reasoning tokens"), default=0, help_text=_("part of completion")
    )

    class Meta(TimestampMixin.Meta):
        verbose_name = _("LLM usage")
        verbose_name_plural = _("LLM usage")
        constraints = [models.UniqueConstraint(fields=("job_uid", "step"), name="dubbing_llmusage_unique_step")]

    def __str__(self):
        return f"{self.job_title or self.job_uid}: {self.step}"
