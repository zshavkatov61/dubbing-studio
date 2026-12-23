import re
import uuid
from pathlib import Path

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.shortcuts import render
from django.utils.translation import gettext as _

import boto3
from botocore.config import Config
from rest_framework import mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response
from rest_framework.views import APIView

from . import host
from .languages import SOURCE_LANGUAGES, TARGET_LANGUAGES, asr_for
from .models import Job, JobStep
from .realtime import notify
from .runner import ensure_steps
from .serializers import (
    UPLOAD_PREFIX,
    JobCreateSerializer,
    JobDetailSerializer,
    JobListSerializer,
    UploadRequestSerializer,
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
        notify(instance, deleted=True)
        instance.delete()  # the GPU worker removes the job's work folder on the host within a minute (host.py)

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
