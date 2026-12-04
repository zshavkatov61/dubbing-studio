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


@login_required
def studio(request):
    langs = {
        "src": [{"code": c, "name": str(n), "asr": asr_for(c)[1]} for c, n in SOURCE_LANGUAGES],
        "targets": [{"code": c, "name": str(n)} for c, n in TARGET_LANGUAGES],
        "max_upload_gb": settings.DUBBING_MAX_UPLOAD_GB,
        "extensions": settings.DUBBING_UPLOAD_EXTENSIONS,
    }
    return render(request, "dubbing/studio.html", {"studio_config": langs})


class JobViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, mixins.DestroyModelMixin, viewsets.GenericViewSet):
    """Dubbing jobs of the current user (staff see all). Create with a video link or an uploaded file (see uploads/)."""

    lookup_field = "uid"
    filterset_fields = ("state", "src_lang")

    def get_queryset(self):
        qs = Job.objects.prefetch_related("steps", "outputs")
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
                source_url=data.get("source_url") or "",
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
        instance.delete()  # the work folder on the GPU host is removed by `manage.py dubbing_cleanup` there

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
