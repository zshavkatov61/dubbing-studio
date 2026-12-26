import re
from pathlib import Path

from django.conf import settings
from django.core.files.storage import default_storage
from django.utils.translation import gettext_lazy as _

from rest_framework import serializers

from . import usage
from .languages import SOURCE_LANGUAGES, TARGET_LANGUAGES
from .models import Editor, Job, JobOutput, JobStep, LLMUsage, is_youtube_url
from .versions import captions_child

UPLOAD_PREFIX = "dubbing/uploads/"


class JobStepSerializer(serializers.ModelSerializer):
    class Meta:
        model = JobStep
        fields = (
            "key",
            "title",
            "order",
            "state",
            "started_at",
            "finished_at",
            "error",
            "progress_done",
            "progress_total",
            "log_tail",
        )


class JobOutputSerializer(serializers.ModelSerializer):
    url = serializers.SerializerMethodField()
    name = serializers.SerializerMethodField()

    class Meta:
        model = JobOutput
        fields = ("kind", "lang", "name", "url", "size")

    def get_url(self, obj) -> str:
        return obj.file.url

    def get_name(self, obj) -> str:
        return Path(obj.file.name).name


class JobListSerializer(serializers.ModelSerializer):
    current_step = serializers.SerializerMethodField()
    data_bytes = serializers.SerializerMethodField()
    steps_done = serializers.SerializerMethodField()
    steps_total = serializers.SerializerMethodField()
    parent = serializers.SerializerMethodField()
    can_captions = serializers.SerializerMethodField()
    captions_child = serializers.SerializerMethodField()

    class Meta:
        model = Job
        fields = (
            "uid",
            "title",
            "source_url",
            "src_lang",
            "target_langs",
            "state",
            "error",
            "created_at",
            "started_at",
            "finished_at",
            "current_step",
            "data_bytes",
            "steps_done",
            "steps_total",
            "use_captions",
            "captions_version",
            "parent",
            "captions_child",
            "can_captions",
        )

    def get_parent(self, obj) -> str | None:
        """The uid of the job this one is a version of, as text: the WebSocket sends this data through plain
        json.dumps, which has no UUID (a version job broke the studio's live list on 2026-12-10)."""
        return str(obj.parent.uid) if obj.parent_id else None

    def get_captions_child(self, obj) -> str | None:
        """The uid of this job's version by the YouTube captions, once it exists."""
        child = captions_child(obj)
        return str(child.uid) if child else None

    def get_can_captions(self, obj) -> bool:
        """A version of this job by the video's YouTube captions can be made (a finished job of a YouTube link that
        has none yet)."""
        return obj.is_youtube and not obj.use_captions and obj.state == Job.State.DONE and not captions_child(obj)

    def _steps(self, obj):
        return list(obj.steps.all())  # prefetched

    def get_data_bytes(self, obj) -> int | None:
        """Everything the job keeps: its work folder on the host, its results and the uploaded original."""
        outs = sum(o.size or 0 for o in obj.outputs.all())  # prefetched
        if obj.work_bytes is None and not outs and not obj.source_bytes:
            return None
        return (obj.work_bytes or 0) + outs + (obj.source_bytes or 0)

    def get_current_step(self, obj) -> str | None:
        """The failed step, else every step running now (several run side by side): "Translation to en, Voicing ru"."""
        steps = self._steps(obj)
        failed = next((s for s in steps if s.state == JobStep.State.FAILED), None)
        if failed:
            return failed.title
        return ", ".join(s.title for s in steps if s.state == JobStep.State.RUNNING) or None

    def get_steps_done(self, obj) -> int:
        return sum(s.state == JobStep.State.DONE for s in self._steps(obj))

    def get_steps_total(self, obj) -> int:
        return len(self._steps(obj))


class LLMUsageSerializer(serializers.ModelSerializer):
    cost = serializers.SerializerMethodField()

    class Meta:
        model = LLMUsage
        fields = ("step", "lang", "model", "requests", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost")

    def get_cost(self, obj) -> float | None:
        return usage.cost(obj.prompt_tokens, obj.completion_tokens)


class JobDetailSerializer(JobListSerializer):
    steps = JobStepSerializer(many=True, read_only=True)
    outputs = JobOutputSerializer(many=True, read_only=True)
    llm_usage = serializers.SerializerMethodField()
    llm_totals = serializers.SerializerMethodField()
    currency = serializers.SerializerMethodField()
    source_file_url = serializers.SerializerMethodField()

    class Meta(JobListSerializer.Meta):
        fields = (
            *JobListSerializer.Meta.fields,
            "media_seconds",
            "work_bytes",
            "source_bytes",
            "source_file_url",
            "lang_shares",
            "steps",
            "outputs",
            "llm_usage",
            "llm_totals",
            "currency",
        )

    def get_source_file_url(self, obj) -> str:
        """The uploaded original in the storage (jobs started from a file); jobs from a link have source_url."""
        return obj.source_file.url if obj.source_file else ""

    def _rows(self, obj):
        return sorted(obj.llm_usage.all(), key=lambda r: (r.step != "cast", r.step))

    def get_llm_usage(self, obj) -> list:
        return LLMUsageSerializer(self._rows(obj), many=True).data

    def get_llm_totals(self, obj) -> dict:
        return usage.totals(self._rows(obj))

    def get_currency(self, obj) -> str | None:
        return settings.DUBBING_LLM_CURRENCY if usage.priced() else None


class JobCreateSerializer(serializers.Serializer):
    src_lang = serializers.ChoiceField(choices=SOURCE_LANGUAGES)
    target_langs = serializers.ListField(child=serializers.ChoiceField(choices=TARGET_LANGUAGES), min_length=1)
    lang_shares = serializers.DictField(
        child=serializers.IntegerField(min_value=1, max_value=100), required=False, default=dict
    )
    source_url = serializers.URLField(required=False, allow_blank=True, max_length=1000)
    upload_key = serializers.CharField(required=False, allow_blank=True, max_length=500)
    use_captions = serializers.BooleanField(required=False, default=False)
    captions_version = serializers.BooleanField(required=False, default=False)

    def validate(self, attrs):
        url, key = attrs.get("source_url") or "", attrs.get("upload_key") or ""
        if bool(url) == bool(key):
            raise serializers.ValidationError(_("Give either a video link or an uploaded file."))
        for field in ("use_captions", "captions_version"):
            if attrs.get(field) and not is_youtube_url(url):
                raise serializers.ValidationError({field: _("Captions can be used for YouTube links only.")})
        if url and not url.lower().startswith(("http://", "https://")):
            raise serializers.ValidationError({"source_url": _("The link must start with http:// or https://")})
        if key and (not key.startswith(UPLOAD_PREFIX) or ".." in key or not default_storage.exists(key)):
            raise serializers.ValidationError({"upload_key": _("The uploaded file was not found; upload it again.")})
        targets = list(dict.fromkeys(attrs["target_langs"]))
        if attrs["src_lang"] in targets:
            raise serializers.ValidationError({"target_langs": _("A target language must differ from the source.")})
        attrs["target_langs"] = targets
        shares = attrs["lang_shares"]
        if shares and (set(shares) != set(targets) or sum(shares.values()) != 100):
            raise serializers.ValidationError(
                {"lang_shares": _("Give every target language its part of the load, 100 % in all.")}
            )
        return attrs


class UploadRequestSerializer(serializers.Serializer):
    filename = serializers.CharField(max_length=255)
    size = serializers.IntegerField(min_value=1)
    content_type = serializers.CharField(max_length=100, required=False, allow_blank=True)

    def validate_filename(self, value):
        if Path(value).suffix.lower() not in settings.DUBBING_UPLOAD_EXTENSIONS:
            raise serializers.ValidationError(_("Unsupported file type."))
        return value

    def validate_size(self, value):
        if value > settings.DUBBING_MAX_UPLOAD_GB * 2**30:
            raise serializers.ValidationError(
                _("The file is larger than %(gb)s GB.") % {"gb": settings.DUBBING_MAX_UPLOAD_GB}
            )
        return value


LINE_ID = re.compile(r"^[A-Z]{1,3}\d{1,6}$")  # L012 (the pipeline's lines), N003 (lines added in the editor)
LABEL = re.compile(r"^[\w?]{1,40}$")  # CHR_03, SPK_91?, NEW_2
MODES = ("original", "mute", "dub")


def clean_sample(v):
    """A voice sample chosen by hand: a whole line, or any stretch of the original (0.5-30 s) with its words."""
    if not isinstance(v, dict):
        return None
    if isinstance(v.get("line"), str) and LINE_ID.match(v["line"]):
        return {"line": v["line"]}
    try:
        a, b = round(float(v["start"]), 2), round(float(v["end"]), 2)
    except (KeyError, TypeError, ValueError):
        return None
    if a < 0 or not 0.5 <= b - a <= 30:
        return None
    return {"start": a, "end": b, "text": str(v.get("text") or "")[:1000]}


def clean_spans(v):
    """Pieces of a take, [[from, to], ...] in seconds: sorted, the overlapping ones joined, at most 50."""
    out = []
    for pair in v if isinstance(v, list) else []:
        try:
            a, b = round(float(pair[0]), 3), round(float(pair[1]), 3)
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= a < b <= 600:
            out.append([a, b])
    out.sort()
    joined = []
    for a, b in out[:50]:
        if joined and a <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], b)
        else:
            joined.append([a, b])
    return joined


def clean_audio(v):
    """What a person did to the sound of a line's take (gpu/scripts/dub_place.py shaped / place): seconds cut at its
    start and its end, pieces taken out or silenced, a tempo, fades. Only what differs from "nothing" is kept."""
    out = {}
    if not isinstance(v, dict):
        return out
    for key, lo, hi, nothing in (
        ("head", 0, 600, 0),
        ("tail", 0, 600, 0),
        ("speed", 0.6, 1.6, 1),
        ("fade_in", 0, 5, 0),
        ("fade_out", 0, 5, 0),
    ):
        try:
            x = round(float(v[key]), 3)
        except (KeyError, TypeError, ValueError):
            continue
        if lo <= x <= hi and x != nothing:
            out[key] = x
    for key in ("cuts", "mutes"):
        pieces = clean_spans(v.get(key))
        if pieces:
            out[key] = pieces
    return out


def clean_line(v, added=False):
    """One line's changes with only the keys and values the scripts understand (gpu/scripts/dub_edits.py)."""
    out = {}
    if not isinstance(v, dict):
        return out
    if isinstance(v.get("text"), str) and (v["text"].strip() or added):  # an added line may wait for its translation
        out["text"] = v["text"].strip()[:2000]
    if not added and isinstance(v.get("src"), str) and v["src"].strip():
        out["src"] = v["src"].strip()[:2000]
    if isinstance(v.get("speaker"), str) and LABEL.match(v["speaker"]):
        out["speaker"] = v["speaker"]
    if v.get("mode") in MODES:
        out["mode"] = v["mode"]
    sample = clean_sample(v.get("sample"))
    if sample:
        out["sample"] = sample
    for key, lo, hi in (("at", 0, 1e6), ("until", 0, 1e6), ("gain", -24, 24), ("pitch", 0.7, 1.4)) + (
        (("start", 0, 1e6), ("end", 0, 1e6)) if added else ()
    ):
        try:
            x = float(v[key])
        except (KeyError, TypeError, ValueError):
            continue
        if lo <= x <= hi:
            out[key] = round(x, 3)
    if out.get("gain") == 0:
        del out["gain"]
    if out.get("pitch") == 1:
        del out["pitch"]
    audio = clean_audio(v.get("audio"))
    if audio:
        out["audio"] = audio
    if added and isinstance(v.get("text_src"), str):
        out["text_src"] = v["text_src"][:2000]
    if v.get("hidden") is True:
        out["hidden"] = True
    return out


def clean_edits(data) -> dict:
    """What a person changed in the editor, reduced to what the scripts understand; anything else is dropped."""
    if not isinstance(data, dict):
        raise serializers.ValidationError(_("The changes must be an object."))
    out = {"lines": {}, "added": {}, "characters": {}, "roles": {}}
    for i, v in list((data.get("lines") or {}).items())[:5000]:
        if LINE_ID.match(str(i)):
            line = clean_line(v)
            if line:
                out["lines"][i] = line
    for i, v in list((data.get("added") or {}).items())[:2000]:
        line = clean_line(v, added=True)
        if LINE_ID.match(str(i)) and "start" in line and line.get("end", 0) - line["start"] >= 0.2 and "text" in line:
            out["added"][i] = line
    for label, v in list((data.get("characters") or {}).items())[:200]:
        sample = clean_sample((v or {}).get("sample")) if isinstance(v, dict) else None
        if LABEL.match(str(label)) and sample:
            out["characters"][label] = {"sample": sample}
    for label, v in list((data.get("roles") or {}).items())[:100]:
        if LABEL.match(str(label)) and isinstance(v, str) and v.strip():
            out["roles"][label] = v.strip()[:200]
    return out


class EditorSerializer(serializers.ModelSerializer):
    """An editor as its page needs it. Plain values only: the WebSocket sends it through json.dumps."""

    job = serializers.SerializerMethodField()
    title = serializers.SerializerMethodField()
    src_lang = serializers.SerializerMethodField()
    files = serializers.SerializerMethodField()
    state_url = serializers.SerializerMethodField()
    video_url = serializers.SerializerMethodField()
    outputs = serializers.SerializerMethodField()

    class Meta:
        model = Editor
        fields = (
            "job",
            "title",
            "src_lang",
            "lang",
            "state",
            "edits",
            "revision",
            "version",
            "dirty",
            "queue",
            "progress",
            "error",
            "result",
            "files",
            "state_url",
            "video_url",
            "outputs",
            "updated_at",
        )

    def get_job(self, obj) -> str:
        return str(obj.job.uid)

    def get_title(self, obj) -> str:
        return obj.job.title or obj.job.source_url or str(obj.job.uid)

    def get_src_lang(self, obj) -> str:
        return obj.job.src_lang

    def get_files(self, obj) -> str:
        """Where the editor's files are: state.json names them from <files><lang>/. Made from a file's address, so
        the closing slash is there whatever the storage does with a folder's name."""
        return default_storage.url(f"{obj.prefix}x")[:-1]

    def get_state_url(self, obj) -> str | None:
        if obj.state != Editor.State.READY:
            return None
        return f"{default_storage.url(f'{obj.prefix}{obj.lang}/state.json')}?v={obj.version}"

    def get_video_url(self, obj) -> str | None:
        """The job's video in this language: the picture the editor plays (its own sound is switched off)."""
        out = next((o for o in obj.job.outputs.all() if o.lang == obj.lang and o.kind == JobOutput.Kind.VIDEO), None)
        return out.file.url if out else None

    def get_outputs(self, obj) -> list:
        """The job's files in this language (video, audio, subtitles, translation table), to download."""
        outs = [o for o in obj.job.outputs.all() if o.lang == obj.lang]
        return [{"kind": o.kind, "name": Path(o.file.name).name, "url": o.file.url, "size": o.size} for o in outs]
