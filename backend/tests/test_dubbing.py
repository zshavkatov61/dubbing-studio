"""Dubbing app: API rules, step planning, the runner's step loop (scripts stubbed), the worker restart handler.
No external services: storage, Celery and the GPU scripts are replaced with fakes."""

import os
from unittest import mock

from django.test import override_settings
from django.urls import reverse

import pytest
from rest_framework.test import APIClient

from dubbing import runner as runner_mod
from dubbing import signals
from dubbing.models import Job, JobStep
from dubbing.steps import plan


@pytest.fixture
def api(user):
    c = APIClient()
    c.force_authenticate(user)
    return c


@pytest.fixture
def no_queue():
    with mock.patch("dubbing.views.enqueue") as enqueue:
        yield enqueue


def make_job(owner, **kw):
    job = Job.objects.create(
        owner=owner,
        src_lang=kw.pop("src_lang", "uz"),
        target_langs=kw.pop("targets", ["ru"]),
        source_url=kw.pop("source_url", "https://example.com/v"),
        **kw,
    )
    runner_mod.ensure_steps(job)
    return job


def test_plan_has_per_language_steps():
    keys = [k for k, _ in plan("uz", ["ru", "en"])]
    assert keys[:6] == ["fetch", "separate", "stt", "diarize", "lines", "cast"]
    assert keys[6:9] == ["translate:ru", "tts:ru", "mix:ru"]
    assert keys[9:12] == ["translate:en", "tts:en", "mix:en"]
    assert keys[-1] == "report"


@pytest.mark.django_db
def test_api_requires_login():
    r = APIClient().get("/api/v1/dubbing/jobs/")
    assert r.status_code in (401, 403)


@pytest.mark.django_db
def test_create_with_link_queues_job(api, user, no_queue, django_capture_on_commit_callbacks):
    with django_capture_on_commit_callbacks(execute=True):
        r = api.post(
            "/api/v1/dubbing/jobs/",
            {"src_lang": "uz", "target_langs": ["ru", "en"], "source_url": "https://youtu.be/x"},
            format="json",
        )
    assert r.status_code == 201, r.data
    job = Job.objects.get(uid=r.data["uid"])
    assert job.owner == user and job.state == Job.State.QUEUED
    assert job.steps.count() == len(plan("uz", ["ru", "en"]))
    no_queue.assert_called_once()


@pytest.mark.django_db
@pytest.mark.parametrize(
    "body",
    [
        {"src_lang": "uz", "target_langs": ["ru"]},  # neither link nor file
        {"src_lang": "uz", "target_langs": ["uz"], "source_url": "https://youtu.be/x"},  # target == source
        {"src_lang": "xx", "target_langs": ["ru"], "source_url": "https://youtu.be/x"},  # unknown source
        {"src_lang": "uz", "target_langs": ["ru"], "upload_key": "../etc/passwd"},  # outside the upload prefix
    ],
)
def test_create_rejects_bad_input(api, no_queue, body):
    assert api.post("/api/v1/dubbing/jobs/", body, format="json").status_code == 400
    assert not Job.objects.exists()


@pytest.mark.django_db
def test_users_see_only_their_jobs(api, user, superuser):
    make_job(user)
    make_job(superuser)
    assert api.get("/api/v1/dubbing/jobs/").data["count"] == 1


@pytest.mark.django_db
def test_cancel_queued_and_resume(api, user, no_queue, django_capture_on_commit_callbacks):
    job = make_job(user)
    r = api.post(f"/api/v1/dubbing/jobs/{job.uid}/cancel/")
    assert r.data["state"] == Job.State.CANCELLED
    with django_capture_on_commit_callbacks(execute=True):
        r = api.post(f"/api/v1/dubbing/jobs/{job.uid}/resume/")
    assert r.data["state"] == Job.State.QUEUED
    no_queue.assert_called_once()


@pytest.mark.django_db
def test_cancel_running_sets_flag_and_delete_is_refused(api, user):
    job = make_job(user, state=Job.State.RUNNING)
    api.post(f"/api/v1/dubbing/jobs/{job.uid}/cancel/")
    job.refresh_from_db()
    assert job.cancel_requested and job.state == Job.State.RUNNING
    assert api.delete(f"/api/v1/dubbing/jobs/{job.uid}/").status_code == 400


@pytest.mark.django_db
def test_upload_url_checks_type_and_size(api):
    assert api.post("/api/v1/dubbing/uploads/", {"filename": "x.exe", "size": 10}, format="json").status_code == 400
    assert api.post("/api/v1/dubbing/uploads/", {"filename": "x.mp4", "size": 10**13}, format="json").status_code == 400
    r = api.post(
        "/api/v1/dubbing/uploads/", {"filename": "клип 1.mp4", "size": 1000, "content_type": "video/mp4"}, format="json"
    )
    assert r.status_code == 200
    assert r.data["upload_key"].startswith("dubbing/uploads/") and r.data["method"] == "PUT"
    assert "X-Amz-Signature" in r.data["url"]


@pytest.mark.django_db
def test_studio_page_needs_login(client, user):
    url = reverse("dubbing:studio")
    assert client.get(url).status_code == 302
    client.force_login(user)
    r = client.get(url)
    assert r.status_code == 200 and b"/api/v1/dubbing/" in r.content


@pytest.mark.django_db
def test_runner_runs_steps_and_resumes_after_failure(user, tmp_path):
    job = make_job(user, targets=["ru"])
    calls = []

    def ok(step, logfile, lang):
        calls.append(step.key)

    def boom(step, logfile, lang):
        calls.append(step.key)
        raise runner_mod.StepError("exit code 1\nGLM down")

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(job)
        names = ["fetch", "separate", "stt", "diarize", "lines", "cast", "translate", "tts", "mix", "report"]
        for n in names:
            setattr(r, f"st_{n}", boom if n == "translate" else ok)
        assert r.run() == Job.State.FAILED
        job.refresh_from_db()
        assert "GLM down" in job.steps.get(key="translate:ru").error
        assert job.steps.filter(state=JobStep.State.DONE).count() == 6

        calls.clear()
        r2 = runner_mod.Runner(job)
        for n in names:
            setattr(r2, f"st_{n}", ok)
        job.steps.filter(state=JobStep.State.FAILED).update(state=JobStep.State.PENDING)
        assert r2.run() == Job.State.DONE
        assert calls == ["translate:ru", "tts:ru", "mix:ru", "report"]  # done steps are not repeated


@pytest.mark.django_db
def test_runner_stops_on_cancel_flag(user, tmp_path):
    job = make_job(user)
    Job.objects.filter(pk=job.pk).update(cancel_requested=True)
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        assert runner_mod.Runner(job).run() == Job.State.CANCELLED
    job.refresh_from_db()
    assert not job.cancel_requested


@pytest.mark.django_db
def test_sh_kills_step_on_cancel(user, tmp_path):
    job = make_job(user)
    step = job.steps.get(key="fetch")
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(job)
        r.LOGS.mkdir(parents=True)
        Job.objects.filter(pk=job.pk).update(cancel_requested=True)
        with (
            mock.patch("dubbing.runner.time.monotonic", side_effect=[100.0, 200.0, 300.0, 400.0]),
            pytest.raises(runner_mod.Cancelled),
        ):
            r.sh(["sleep", "30"], step, r.LOGS / "fetch.log")


@pytest.mark.django_db
def test_gpu_worker_restart_marks_running_jobs(user):
    job = make_job(user, state=Job.State.RUNNING)
    JobStep.objects.filter(job=job, key="stt").update(state=JobStep.State.RUNNING)
    with mock.patch.dict(os.environ, {"DUBBING_GPU_WORKER": "1"}):
        signals.mark_interrupted_jobs()
    job.refresh_from_db()
    assert job.state == Job.State.FAILED
    assert job.steps.get(key="stt").state == JobStep.State.FAILED


@pytest.mark.django_db
def test_default_worker_restart_leaves_jobs_alone(user):
    job = make_job(user, state=Job.State.RUNNING)
    with mock.patch.dict(os.environ, {"DUBBING_GPU_WORKER": ""}):
        signals.mark_interrupted_jobs()
    job.refresh_from_db()
    assert job.state == Job.State.RUNNING


def test_behind_tls_switch():
    """DJANGO_BEHIND_TLS=False keeps prod but drops the HTTPS-only flags (internal access over plain HTTP)."""
    import subprocess
    import sys

    code = (
        "import django,os;os.environ['DJANGO_SETTINGS_MODULE']='config.settings';"
        "from django.conf import settings as s;"
        "print(s.SECURE_SSL_REDIRECT, s.SESSION_COOKIE_SECURE, s.SECURE_HSTS_SECONDS, s.DEBUG)"
    )
    env = {
        **os.environ,
        "ENVIRONMENT": "prod",
        "DJANGO_SECRET_KEY": "x" * 64,
        "DJANGO_SETTINGS_MODULE": "config.settings",
    }
    on = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    off = subprocess.run(
        [sys.executable, "-c", code],
        env={**env, "DJANGO_BEHIND_TLS": "False"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert on.stdout.split() == ["True", "True", "31536000", "False"]
    assert off.stdout.split() == ["False", "False", "0", "False"]
