import re
import uuid
from pathlib import Path

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import Http404
from django.shortcuts import get_object_or_404, render
from django.utils.translation import gettext as _

import boto3
from botocore.config import Config
from rest_framework import mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.response import Response
from rest_framework.views import APIView

from . import editing, host
from .editor_texts import TEXTS
from .languages import SOURCE_LANGUAGES, TARGET_LANGUAGES, asr_for
from .models import Editor, Job, JobStep
from .realtime import notify
from .runner import ensure_steps
from .serializers import (
    LINE_ID,
    UPLOAD_PREFIX,
    EditorSerializer,
    JobCreateSerializer,
    JobDetailSerializer,
    JobListSerializer,
    UploadRequestSerializer,
    clean_edits,
)
from .tasks import enqueue
from .versions import captions_child, make_captions_version


@login_required
def studio(request):
    langs = {
        "src": [{"code": c, "name": str(n), "asr": asr_for(c)[1]} for c, n in SOURCE_LANGUAGES],
        "targets": [{"code": c, "name": str(n)} for c, n in TARGET_LANGUAGES],
        "llm_slots": settings.DUBBING_LLM_SLOTS,
        "max_upload_gb": settings.DUBBING_MAX_UPLOAD_GB,
        "extensions": settings.DUBBING_UPLOAD_EXTENSIONS,
    }
    return render(request, "dubbing/studio.html", {"studio_config": langs})


@login_required
def editor_page(request, uid, lang):
    """The editor of one language of a finished job: a timeline of who says what, the voice each line was cloned
    from, and the tools to change them (templates/dubbing/editor.html; the data comes over the API)."""
    jobs = Job.objects.all() if request.user.is_staff else Job.objects.filter(owner=request.user)
    job = get_object_or_404(jobs, uid=uid)
    if lang not in job.target_langs:
        raise Http404
    names = dict(TARGET_LANGUAGES)
    config = {
        "uid": str(job.uid),
        "lang": lang,
        "lang_name": str(names.get(lang, lang)),
        "src_lang": job.src_lang,
        "title": job.title or job.source_url or str(job.uid),
        "langs": [{"code": c, "name": str(names.get(c, c))} for c in job.target_langs],
    }
    texts = {k: str(v) for k, v in TEXTS.items()}
    return render(request, "dubbing/editor.html", {"editor_config": config, "editor_texts": texts})


class JobViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, mixins.DestroyModelMixin, viewsets.GenericViewSet):
    """Dubbing jobs of the current user (staff see all). Create with a video link or an uploaded file (see uploads/)."""

    lookup_field = "uid"
    filterset_fields = ("state", "src_lang")

    def get_queryset(self):
        qs = Job.objects.select_related("parent").prefetch_related("steps", "outputs", "llm_usage", "versions")
        user = self.request.user
        return qs if user.is_staff else qs.filter(owner=user)

    def get_serializer_class(self):
        if self.action == "list":
            return JobListSerializer
        if self.action == "create":
            return JobCreateSerializer
        return JobDetailSerializer

    def create(self, request, *args, **kwargs):
        ser = JobCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        data = ser.validated_data
        with transaction.atomic():
            job = Job(
                owner=request.user,
                src_lang=data["src_lang"],
                target_langs=data["target_langs"],
                lang_shares=data["lang_shares"],
                source_url=data.get("source_url") or "",
                use_captions=data.get("use_captions", False),
                # our recognition first; the captions version is made next to it when this job is done
                captions_version=data.get("captions_version", False) and not data.get("use_captions", False),
            )
            if data.get("upload_key"):
                job.source_file.name = data["upload_key"]  # already in the bucket (presigned upload)
                job.title = Path(data["upload_key"]).stem[:300]
            job.save()
            ensure_steps(job)
            transaction.on_commit(lambda: (enqueue(job), notify(job)))
        return Response(JobDetailSerializer(job).data, status=status.HTTP_201_CREATED)

    def perform_destroy(self, instance):
        if instance.is_active:
            raise ValidationError(_("Stop the job first."))
        for out in instance.outputs.all():
            out.file.delete(save=False)
        if instance.source_file:
            instance.source_file.delete(save=False)
        if instance.editors.exists():
            editing.delete_files(instance)
        notify(instance, deleted=True)
        instance.delete()  # the GPU worker removes the job's work folder on the host within a minute (host.py)

    # ------------------------------------------------------------------ the editor of a finished dub
    def _editor(self, lang, create=False):
        job = self.get_object()
        if lang not in job.target_langs:
            raise NotFound
        if create:
            if job.state != Job.State.DONE:
                raise ValidationError(_("Wait until the job is finished."))
            return Editor.objects.select_related("job").get_or_create(job=job, lang=lang)[0]
        editor = Editor.objects.select_related("job").filter(job=job, lang=lang).first()
        if editor is None:
            raise NotFound
        return editor

    @staticmethod
    def _redo(data) -> dict:
        """What a `redo` request names, checked: the steps in the studio's order and the part they are for."""
        steps = data.get("steps")
        if not isinstance(steps, list) or not steps or not set(steps) <= set(editing.REDO):
            raise ValidationError({"steps": _("Name the steps.")})
        steps = [s for s in editing.REDO if s in steps]
        lines = data.get("lines")
        if lines is not None:
            if "hear" in steps:
                raise ValidationError({"steps": _("Speech is recognised in a stretch of the timeline, not in lines.")})
            if not isinstance(lines, list) or not lines or len(lines) > editing.MAX_LINES:
                raise ValidationError({"lines": _("Name the lines.")})
            if not all(isinstance(i, str) and LINE_ID.match(i) for i in lines):
                raise ValidationError({"lines": _("Name the lines.")})
            return {"steps": steps, "lines": list(dict.fromkeys(lines))}
        try:
            start, end = round(float(data["start"]), 2), round(float(data["end"]), 2)
        except (KeyError, TypeError, ValueError):
            raise ValidationError({"start": _("Mark the stretch.")}) from None
        if start < 0 or end - start < 0.3:
            raise ValidationError({"start": _("Mark the stretch.")})
        if "hear" in steps and end - start > editing.HEAR_MAX_S:
            limit = _("Speech is recognised again in at most %(n)s minutes at once.")
            raise ValidationError({"start": limit % {"n": editing.HEAR_MAX_S // 60}})
        return {"steps": steps, "start": start, "end": end}

    @action(detail=True, methods=["get", "patch"], url_path=r"editor/(?P<lang>[a-z]{2,3})")
    def editor(self, request, uid=None, lang=None):
        """GET: the editor of this language. PATCH {"edits": {...}, "revision": n}: save what the person changed
        (n = the revision the page has; another tab saved meanwhile: 409 with the editor as it is now)."""
        editor = self._editor(lang)
        if request.method == "PATCH":
            edits = clean_edits(request.data.get("edits"))
            with transaction.atomic():
                e = Editor.objects.select_for_update().get(pk=editor.pk)
                if request.data.get("revision") is not None and request.data["revision"] != e.revision:
                    editor.refresh_from_db()
                    return Response(EditorSerializer(editor).data, status=status.HTTP_409_CONFLICT)
                e.edits, e.revision, e.dirty = edits, e.revision + 1, True
                e.save(update_fields=["edits", "revision", "dirty", "updated_at"])
            editor.refresh_from_db()
            editing.notify_editor(editor)
        return Response(EditorSerializer(editor).data)

    @action(
        detail=True,
        methods=["post"],
        url_path=r"editor/(?P<lang>[a-z]{2,3})/(?P<verb>open|prepare|voice|place|take|redo|build)",
    )
    def editor_do(self, request, uid=None, lang=None, verb=None):
        """What the person asks the GPU host to do (editing.py):
        open - the editor, made ready on first use; prepare - its files again; voice {"lines": [...]} - these lines
        voiced again with the changes; place {"lines": [...]} - put in the mix again (moved, louder);
        take {"line": "L012", "n": 2} - the line back to an earlier take; build - the video with all of it;
        redo {"steps": ["hear", "who", "translate", "voice"], "start": 61.2, "end": 75.0} (or "lines": [...]) - the
        studio's own steps again for a stretch of the timeline or the lines named: recognise the speech there (a
        stretch only), find who says each line by the voice, translate, voice."""
        editor = self._editor(lang, create=True)
        waiting = {q["action"] for q in editor.queue}
        if verb == "open":
            if editor.state in (Editor.State.NEW, Editor.State.FAILED) and "prepare" not in waiting:
                editor = editing.ask(editor, "prepare")
            return Response(EditorSerializer(editor).data)
        if verb == "prepare":
            if "prepare" not in waiting:
                editor = editing.ask(editor, "prepare")
            return Response(EditorSerializer(editor).data)
        if editor.state != Editor.State.READY:
            raise ValidationError(_("The editor is not ready yet."))
        if verb in ("voice", "place"):
            lines = request.data.get("lines")
            if not isinstance(lines, list) or not lines or len(lines) > editing.MAX_LINES:
                raise ValidationError({"lines": _("Name the lines.")})
            if not all(isinstance(i, str) and LINE_ID.match(i) for i in lines):
                raise ValidationError({"lines": _("Name the lines.")})
            editor = editing.ask(editor, verb, lines=list(dict.fromkeys(lines)))
        elif verb == "redo":
            editor = editing.ask(editor, "redo", **self._redo(request.data))
        elif verb == "take":
            line, n = request.data.get("line"), request.data.get("n")
            if not isinstance(line, str) or not LINE_ID.match(line) or not isinstance(n, int) or not 1 <= n <= 999:
                raise ValidationError({"line": _("Name the line and its take.")})
            editor = editing.ask(editor, "take", line=line, n=n)
        elif "build" not in {q["action"] for q in editor.queue if not q.get("running")}:
            editor = editing.ask(editor, "build")
        return Response(EditorSerializer(editor).data)

    @action(detail=True, methods=["post"])
    def cancel(self, request, uid=None):
        job = self.get_object()
        if job.state == Job.State.QUEUED:
            # Not started: the task sees the state when (if) it is picked up and does nothing.
            Job.objects.filter(pk=job.pk).update(state=Job.State.CANCELLED, error=_("cancelled"))
        elif job.state == Job.State.RUNNING:
            Job.objects.filter(pk=job.pk).update(cancel_requested=True)  # the runner stops the step within seconds
        job.refresh_from_db()
        notify(job)
        return Response(JobDetailSerializer(job).data)

    @action(detail=True, methods=["post"])
    def captions(self, request, uid=None):
        """A new version of a finished YouTube job with the lines' text from the video's captions, next to the original
        (which stays as it is). It reuses the original's work on the GPU host - audio, recognition timings, speakers,
        cast - and redoes translation, voicing and the mix."""
        job = self.get_object()
        if not job.is_youtube or job.use_captions:
            raise ValidationError(_("Captions can be used for YouTube links only."))
        if job.state != Job.State.DONE:
            raise ValidationError(_("Wait until the job is finished."))
        if captions_child(job):
            raise ValidationError(_("A version by the YouTube captions already exists."))
        new = make_captions_version(job, owner=request.user)
        return Response(JobDetailSerializer(new).data, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=["post"])
    def resume(self, request, uid=None):
        job = self.get_object()
        if job.is_active:
            raise ValidationError(_("The job is already queued or running."))
        if job.state == Job.State.DONE:
            raise ValidationError(_("The job is finished."))
        with transaction.atomic():
            job.steps.filter(state__in=[JobStep.State.FAILED, JobStep.State.CANCELLED, JobStep.State.RUNNING]).update(
                state=JobStep.State.PENDING, error=""
            )
            Job.objects.filter(pk=job.pk).update(
                state=Job.State.QUEUED, error="", cancel_requested=False, auto_resumes=0
            )
            transaction.on_commit(lambda: enqueue(job))
        job.refresh_from_db()
        notify(job)
        return Response(JobDetailSerializer(job).data)


class HostView(APIView):
    """The GPU host's disk: total / used / free bytes and `low` (under twice DUBBING_MIN_FREE_GB), measured by the
    GPU worker every minute; null while the worker is not running. Also pushed over the WebSocket."""

    def get(self, request):
        return Response(host.current())


class UploadView(APIView):
    """Step 1 of a file upload: a presigned PUT URL for the bucket. The browser sends the file straight to storage
    (no multi-GB request through Django), then creates the job with the returned upload_key."""

    def post(self, request):
        ser = UploadRequestSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        name = re.sub(r"[^\w.\- ]+", "", Path(ser.validated_data["filename"]).name, flags=re.UNICODE).strip() or "video"
        key = f"{UPLOAD_PREFIX}{uuid.uuid4().hex}/{name}"
        s3 = settings.DUBBING_S3
        client = boto3.client(
            "s3",
            endpoint_url=settings.DUBBING_S3_PUBLIC_ENDPOINT,
            aws_access_key_id=s3["access_key"],
            aws_secret_access_key=s3["secret_key"],
            region_name=s3["region"],
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        content_type = ser.validated_data.get("content_type") or "application/octet-stream"
        url = client.generate_presigned_url(
            "put_object",
            Params={"Bucket": s3["bucket"], "Key": key, "ContentType": content_type},
            ExpiresIn=6 * 3600,
        )
        return Response({"upload_key": key, "url": url, "method": "PUT", "headers": {"Content-Type": content_type}})


@login_required
def usage_report(request):
    """LLM usage by day or month (and user, for staff): jobs, video minutes, requests, tokens, tokens per video
    minute, cost. ?format=csv downloads the same table. Users see their own usage, staff everyone's."""
    import csv
    from collections import defaultdict
    from datetime import date, timedelta

    from django.http import HttpResponse
    from django.utils import timezone

    from . import usage as u
    from .models import LLMUsage

    group = request.GET.get("group", "month") if request.GET.get("group") in ("day", "month") else "month"
    today = timezone.localdate()
    try:
        since = date.fromisoformat(request.GET["since"]) if request.GET.get("since") else None
        until = date.fromisoformat(request.GET["until"]) if request.GET.get("until") else today
    except ValueError:
        since, until = None, today
    since = since or (today - timedelta(days=30 if group == "day" else 365))
    rows = LLMUsage.objects.filter(created_at__date__gte=since, created_at__date__lte=until).select_related("owner")
    if not request.user.is_staff:
        rows = rows.filter(owner=request.user)
    elif request.GET.get("user"):
        rows = rows.filter(owner_id=request.GET["user"])

    agg = defaultdict(lambda: {**dict.fromkeys(u.FIELDS, 0), "jobs": {}})
    for r in rows:
        d = timezone.localtime(r.created_at).date()
        period = d if group == "day" else d.replace(day=1)
        who = r.owner.get_username() if r.owner else "—"
        a = agg[(period, who)]
        for k in u.FIELDS:
            a[k] += getattr(r, k)
        a["jobs"][r.job_uid] = r.job_media_seconds or 0
    table = []
    for (period, who), a in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1]), reverse=True):
        minutes = sum(a["jobs"].values()) / 60
        tokens = a["prompt_tokens"] + a["completion_tokens"]
        table.append(
            {
                "period": period.isoformat() if group == "day" else period.strftime("%Y-%m"),
                "user": who,
                "jobs": len(a["jobs"]),
                "video_min": round(minutes, 1),
                "requests": a["requests"],
                "prompt_tokens": a["prompt_tokens"],
                "completion_tokens": a["completion_tokens"],
                "reasoning_tokens": a["reasoning_tokens"],
                "tokens_per_min": round(tokens / minutes) if minutes else None,
                "cost": u.cost(a["prompt_tokens"], a["completion_tokens"]),
            }
        )
    total = {
        k: sum(row[k] for row in table)
        for k in ("jobs", "video_min", "requests", "prompt_tokens", "completion_tokens", "reasoning_tokens")
    }
    total["video_min"] = round(total["video_min"], 1)
    total["tokens_per_min"] = (
        round((total["prompt_tokens"] + total["completion_tokens"]) / total["video_min"])
        if total["video_min"]
        else None
    )
    total["cost"] = u.cost(total["prompt_tokens"], total["completion_tokens"])

    if request.GET.get("format") == "csv":
        resp = HttpResponse(content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="llm-usage-{since}-{until}.csv"'
        w = csv.writer(resp)
        cols = [
            "period",
            "user",
            "jobs",
            "video_min",
            "requests",
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "tokens_per_min",
            "cost",
        ]
        w.writerow(cols)
        for row in table:
            w.writerow([row[c] for c in cols])
        return resp
    return render(
        request,
        "dubbing/usage.html",
        {
            "table": table,
            "total": total,
            "group": group,
            "since": since,
            "until": until,
            "currency": settings.DUBBING_LLM_CURRENCY if u.priced() else None,
            "query": request.GET.urlencode(),
        },
    )
