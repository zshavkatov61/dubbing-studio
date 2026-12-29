"""Dubbing app: API rules, step planning, the runner's step loop (scripts stubbed), the worker restart handler.
No external services: storage, Celery and the GPU scripts are replaced with fakes."""

import json
import os
import time
from pathlib import Path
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
    # versions (dubbing.versions) queue through dubbing.tasks.enqueue: one mock for both
    with mock.patch("dubbing.views.enqueue") as enqueue, mock.patch("dubbing.tasks.enqueue", enqueue):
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
    assert keys[:6] == ["fetch", "separate", "stt", "diarize", "cast", "lines"]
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

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_STEP_RETRIES=0):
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
def test_gpu_worker_restart_requeues_running_jobs(user):
    job = make_job(user, state=Job.State.RUNNING)
    JobStep.objects.filter(job=job, key="fetch").update(state=JobStep.State.DONE)
    JobStep.objects.filter(job=job, key="stt").update(state=JobStep.State.RUNNING)
    with mock.patch.dict(os.environ, {"DUBBING_GPU_WORKER": "1"}), mock.patch("dubbing.tasks.enqueue") as enq:
        signals.requeue_interrupted_jobs()
    job.refresh_from_db()
    assert job.state == Job.State.QUEUED and job.auto_resumes == 1
    assert job.steps.get(key="stt").state == JobStep.State.PENDING
    assert job.steps.get(key="fetch").state == JobStep.State.DONE  # finished work is kept
    enq.assert_called_once()


@pytest.mark.django_db
def test_default_worker_restart_leaves_jobs_alone(user):
    job = make_job(user, state=Job.State.RUNNING)
    with mock.patch.dict(os.environ, {"DUBBING_GPU_WORKER": ""}):
        signals.requeue_interrupted_jobs()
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


# ---------------------------------------------------------------- self-healing


def fake_runner(job, tmp_path, **steps):
    """A Runner whose step functions are stubs (default: succeed); waits are instant."""
    r = runner_mod.Runner(job)
    for n in ["fetch", "separate", "stt", "diarize", "lines", "cast", "translate", "tts", "mix", "report"]:
        setattr(r, f"st_{n}", steps.get(n, lambda step, logfile, lang: None))
    r.wait = mock.Mock()  # no real sleeping in tests
    return r


@pytest.mark.django_db
def test_llm_outage_waits_and_continues_by_itself(user, tmp_path):
    """Translation fails while the LLM server is down: the job waits (does not fail) and finishes when it is back."""
    job = make_job(user)
    calls = {"n": 0}

    def translate(step, logfile, lang):
        calls["n"] += 1
        if calls["n"] == 1:
            raise runner_mod.LLMUnavailable("78 lines not translated (LLM errors)")

    up = iter([False, False, False, True, True, True])  # the step's check, then two probes while down, then up
    with (
        override_settings(DUBBING_BENCH_DIR=str(tmp_path)),
        mock.patch("dubbing.runner.llm_up", side_effect=lambda: next(up)),
    ):
        r = fake_runner(job, tmp_path, translate=translate)
        assert r.run() == Job.State.DONE
    assert calls["n"] == 2
    assert r.wait.call_count == 2  # two checks while the server was down
    assert "LLM server unavailable" in r.wait.call_args_list[0].args[2]


@pytest.mark.django_db
def test_llm_answering_but_lines_failing_gives_up_after_3_rounds(user, tmp_path):
    job = make_job(user)

    def translate(step, logfile, lang):
        raise runner_mod.LLMUnavailable("3 lines not translated")

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)), mock.patch("dubbing.runner.llm_up", return_value=True):
        assert fake_runner(job, tmp_path, translate=translate).run() == Job.State.FAILED
    job.refresh_from_db()
    assert "3 rounds" in job.steps.get(key="translate:ru").error


@pytest.mark.django_db
def test_transient_failure_is_retried(user, tmp_path):
    job = make_job(user)
    calls = {"n": 0}

    def fetch(step, logfile, lang):
        calls["n"] += 1
        if calls["n"] == 1:
            raise runner_mod.StepError("exit code 1\nyt-dlp: connection reset")

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_STEP_RETRIES=2):
        assert fake_runner(job, tmp_path, fetch=fetch).run() == Job.State.DONE
    assert calls["n"] == 2


@pytest.mark.django_db
def test_bad_input_fails_at_once(user, tmp_path):
    job = make_job(user)
    calls = {"n": 0}

    def fetch(step, logfile, lang):
        calls["n"] += 1
        raise runner_mod.InputError("the file has no audio track")

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_STEP_RETRIES=2):
        assert fake_runner(job, tmp_path, fetch=fetch).run() == Job.State.FAILED
    assert calls["n"] == 1


@pytest.mark.django_db
def test_gpu_busy_waits_then_runs(user, tmp_path):
    job = make_job(user)
    step = job.steps.get(key="separate")
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = fake_runner(job, tmp_path)
        with mock.patch.object(runner_mod.Runner, "gpu_free_gb", side_effect=[3.0, 5.0, 30.0]):
            r.need_gpu(22, step)
    assert r.wait.call_count == 2


@pytest.mark.django_db
def test_llm_step_stops_when_server_goes_quiet(user, tmp_path):
    """The LLM server stops answering while a translation runs: the page says so at once, and after
    DUBBING_LLM_STOP_MIN the script is stopped and the step goes to waiting for the server (LLMUnavailable)."""
    job = make_job(user)
    step = job.steps.get(key="translate:ru")
    with (
        override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_LLM_STOP_MIN=0.01),
        mock.patch("dubbing.runner.LLM_PROBE_S", 0),
        mock.patch("dubbing.runner.llm_up", return_value=False),
    ):
        r = runner_mod.Runner(job)
        r.LOGS.mkdir(parents=True)
        log = r.LOGS / "translate_ru.log"
        t0 = time.monotonic()
        with pytest.raises(runner_mod.LLMUnavailable) as err:
            r.sh(["sleep", "30"], step, log)
    assert time.monotonic() - t0 < 15  # stopped, not waited out
    assert "no connection to the LLM server since" in str(err.value) and err.value.since
    assert not r.procs and not r.banners
    assert "requests stopped" in log.read_text()
    step.refresh_from_db()
    assert step.log_tail.startswith("LLM server not answering since")


@pytest.mark.django_db
def test_llm_step_runs_on_when_server_comes_back(user, tmp_path):
    job = make_job(user)
    step = job.steps.get(key="translate:ru")
    up = iter([False] + [True] * 20)
    with (
        override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_LLM_STOP_MIN=10),
        mock.patch("dubbing.runner.LLM_PROBE_S", 0),
        mock.patch("dubbing.runner.llm_up", side_effect=lambda: next(up)),
    ):
        r = runner_mod.Runner(job)
        r.LOGS.mkdir(parents=True)
        r.sh(["sleep", "5"], step, r.LOGS / "translate_ru.log")  # no exception: the server answered again
    step.refresh_from_db()
    assert "not answering" not in step.log_tail


@pytest.mark.django_db
def test_llm_wait_names_when_the_server_went_quiet(user, tmp_path):
    job = make_job(user)
    calls = {"n": 0}

    def translate(step, logfile, lang):
        calls["n"] += 1
        if calls["n"] == 1:
            raise runner_mod.LLMUnavailable("no connection to the LLM server since 18:25", since="18:25")

    up = iter([False, False, True, True])
    with (
        override_settings(DUBBING_BENCH_DIR=str(tmp_path)),
        mock.patch("dubbing.runner.llm_up", side_effect=lambda: next(up)),
    ):
        r = fake_runner(job, tmp_path, translate=translate)
        assert r.run() == Job.State.DONE
    assert "unavailable since 18:25" in r.wait.call_args_list[0].args[2]


def test_glm_progress_tells_silent_requests_from_streaming(tmp_path):
    """glm_client: a request the server has not replied to is not reported as "streaming: 0 tokens"."""
    import sys

    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not (scripts / "glm_client.py").exists():  # the Docker test image holds backend/ only
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    sys.path.insert(0, str(scripts))
    import glm_client

    (tmp_path / "llm_url").write_text("http://llm.example/v1")
    (tmp_path / "llm_key").write_text("k")
    with mock.patch.object(glm_client, "SEC", tmp_path):
        g = glm_client.GLM("m", 8, 1)
    now = time.monotonic()
    g.live = {1: {"tokens": 0, "answering": False, "replied": False, "since": now - 100}}
    assert g.live_summary() == "1 request(s) sent, no reply from the GLM server yet (longest 100 s)"
    g.live[2] = {"tokens": 1500, "answering": True, "replied": True, "since": now - 40}
    assert g.live_summary().startswith("1 request(s) streaming: 1 500 tokens so far (0 reasoning, 1 answering)")
    assert "1 request(s) sent, no reply" in g.live_summary()


def test_glm_failed_key_is_set_aside(tmp_path, monkeypatch, capsys):
    """GLM_KEYS="k1,k2,k3": a key that gets no answer or is refused is not used for a while, by later requests too (it
    is in the shared slot ledger); keys never appear in the output."""
    import io
    import sys
    import urllib.error

    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not (scripts / "glm_client.py").exists():  # the Docker test image holds backend/ only
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    sys.path.insert(0, str(scripts))
    import glm_client

    (tmp_path / "llm_url").write_text("http://llm.example/v1")
    monkeypatch.setenv("GLM_KEYS", "k1, k2,k3")
    monkeypatch.setenv("GLM_STREAM", "0")
    seen, refuse = [], {"Bearer k1"}

    def urlopen(req, timeout):
        key = req.get_header("Authorization")
        seen.append(key)
        if key == "Bearer k1":
            raise urllib.error.URLError(TimeoutError("timed out"))
        if key in refuse:
            raise urllib.error.HTTPError(req.full_url, 401, "unauthorized", {}, None)
        return io.BytesIO(b'{"choices": [{"message": {"content": "ok"}}]}')

    with (
        mock.patch.object(glm_client, "SEC", tmp_path),
        mock.patch("glm_client.urllib.request.urlopen", urlopen),
        mock.patch("glm_client.time.sleep"),
    ):
        g = glm_client.GLM("m", 8, 1, min_interval=0)
        g.slots = glm_client.Slots(tmp_path)
        msgs = [{"role": "user", "content": "hi"}]
        assert g.chat(msgs)["choices"][0]["message"]["content"] == "ok"
        assert seen == ["Bearer k1", "Bearer k2"]
        g.chat(msgs)  # the next request does not try k1 again
        assert seen[-1] == "Bearer k2"
        refuse.add("Bearer k2")  # k2 blocked: 401 -> k3
        g.chat(msgs)
        assert seen[-2:] == ["Bearer k2", "Bearer k3"]
    out = capsys.readouterr().out
    assert "GLM key 1/3: no answer -> set aside for 120 s" in out and "GLM key 2/3: HTTP 401 -> set aside" in out
    assert "k1" not in out and "Bearer" not in out


def test_llm_probe_counts_401_as_up(tmp_path):
    url_file = tmp_path / "llm_url"
    url_file.write_text("http://llm.example/v1")
    import urllib.error

    err401 = urllib.error.HTTPError("http://llm.example/v1/models", 401, "unauthorized", {}, None)
    with override_settings(DUBBING_LLM_URL_FILE=str(url_file)):
        with mock.patch("dubbing.runner.urllib.request.urlopen", side_effect=err401):
            assert runner_mod.llm_up()
        with mock.patch("dubbing.runner.urllib.request.urlopen", side_effect=TimeoutError()):
            assert not runner_mod.llm_up()
        with mock.patch(
            "dubbing.runner.urllib.request.urlopen",
            side_effect=urllib.error.HTTPError("u", 503, "down", {}, None),
        ):
            assert not runner_mod.llm_up()


@pytest.mark.django_db
def test_watchdog_requeues_job_without_heartbeat(user):
    from datetime import timedelta

    from django.utils import timezone

    from dubbing import tasks

    job = make_job(user, state=Job.State.RUNNING)
    old = timezone.now() - timedelta(minutes=30)
    JobStep.objects.filter(job=job).update(updated_at=old)
    Job.objects.filter(pk=job.pk).update(updated_at=old)
    with mock.patch("dubbing.tasks.enqueue") as enq, mock.patch("dubbing.tasks.gpu_queue_length", return_value=1):
        res = tasks.watchdog()
    assert res["requeued"] == [str(job.uid)]
    job.refresh_from_db()
    assert job.state == Job.State.QUEUED and job.auto_resumes == 1
    enq.assert_called_once()


@pytest.mark.django_db
def test_watchdog_gives_up_after_auto_resumes(user):
    from datetime import timedelta

    from django.utils import timezone

    from dubbing import tasks

    job = make_job(user, state=Job.State.RUNNING, auto_resumes=3)
    old = timezone.now() - timedelta(minutes=30)
    JobStep.objects.filter(job=job).update(updated_at=old)
    Job.objects.filter(pk=job.pk).update(updated_at=old)
    with override_settings(DUBBING_AUTO_RESUMES=3), mock.patch("dubbing.tasks.enqueue") as enq:
        tasks.watchdog()
    job.refresh_from_db()
    assert job.state == Job.State.FAILED
    enq.assert_not_called()


@pytest.mark.django_db
def test_watchdog_leaves_live_job_and_resends_lost_queue_message(user):
    from datetime import timedelta

    from django.utils import timezone

    from dubbing import tasks

    live = make_job(user, state=Job.State.RUNNING)  # fresh heartbeat
    with mock.patch("dubbing.tasks.enqueue") as enq:
        assert tasks.watchdog() == {"requeued": [], "reenqueued": []}
    enq.assert_not_called()
    Job.objects.filter(pk=live.pk).update(state=Job.State.DONE)
    lost = make_job(user)  # queued, message lost
    Job.objects.filter(pk=lost.pk).update(updated_at=timezone.now() - timedelta(minutes=20))
    with mock.patch("dubbing.tasks.enqueue") as enq, mock.patch("dubbing.tasks.gpu_queue_length", return_value=0):
        assert tasks.watchdog()["reenqueued"] == [str(lost.uid)]
    enq.assert_called_once()


# ---------------------------------------------------------------- live updates (WebSocket)


@pytest.mark.django_db(transaction=True)
def test_websocket_pushes_job_changes(user, superuser):
    from asgiref.sync import async_to_sync, sync_to_async
    from channels.testing import WebsocketCommunicator

    from config.asgi import application
    from dubbing.realtime import notify

    job = make_job(user)
    other = make_job(superuser)

    async def scenario():
        anon = WebsocketCommunicator(application, "/ws/dubbing/", headers=[(b"origin", b"http://localhost")])
        connected, code = await anon.connect()
        assert not connected or code == 4401
        await anon.disconnect()

        comm = WebsocketCommunicator(application, "/ws/dubbing/", headers=[(b"origin", b"http://localhost")])
        comm.scope["user"] = user
        # AuthMiddlewareStack would overwrite scope["user"] from the session: use the consumer directly
        from dubbing.consumers import JobsConsumer

        comm = WebsocketCommunicator(JobsConsumer.as_asgi(), "/ws/dubbing/")
        comm.scope["user"] = user
        connected, _ = await comm.connect()
        assert connected
        first = await comm.receive_json_from()
        assert first["type"] == "jobs" and [j["uid"] for j in first["jobs"]] == [str(job.uid)]  # not other's
        assert (await comm.receive_json_from())["type"] == "host"  # the GPU host's disk numbers (null here)

        await comm.send_json_to({"watch": str(job.uid)})
        d = await comm.receive_json_from()
        assert d["type"] == "detail" and d["job"]["uid"] == str(job.uid) and d["job"]["steps"]

        await sync_to_async(Job.objects.filter(pk=job.pk).update)(state=Job.State.RUNNING)
        await sync_to_async(notify)(job)
        m1 = await comm.receive_json_from()
        m2 = await comm.receive_json_from()
        assert m1["type"] == "job" and m1["job"]["state"] == "running"
        assert m2["type"] == "detail" and m2["job"]["state"] == "running"

        await sync_to_async(notify)(other)  # someone else's job: nothing arrives
        assert await comm.receive_nothing(timeout=0.3)

        await sync_to_async(notify)(job, deleted=True)
        assert (await comm.receive_json_from()) == {"type": "deleted", "uid": str(job.uid)}
        await comm.disconnect()

    async_to_sync(scenario)()


@pytest.mark.django_db
def test_worker_stop_hands_job_to_next_worker(user, tmp_path):
    """make gpu-restart: the running step is stopped and the job goes back to the queue (finished steps kept)."""
    job = make_job(user)

    def stt(step, logfile, lang):
        raise runner_mod.WorkerStopping

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)), mock.patch("dubbing.tasks.enqueue") as enq:
        assert fake_runner(job, tmp_path, stt=stt).run() == Job.State.QUEUED
    job.refresh_from_db()
    assert job.state == Job.State.QUEUED
    assert job.steps.get(key="fetch").state == JobStep.State.DONE
    assert job.steps.get(key="stt").state == JobStep.State.PENDING
    enq.assert_called_once()


# ---------------------------------------------------------------- LLM usage accounting


@pytest.mark.django_db
def test_usage_from_logs_is_recorded_and_survives_job_deletion(user, tmp_path):
    import json as _json

    from dubbing import usage
    from dubbing.models import LLMUsage

    job = make_job(user, title="Episode")
    Job.objects.filter(pk=job.pk).update(media_seconds=600)
    job.refresh_from_db()
    log = tmp_path / "translate_glm_ru_log.json"
    log.write_text(
        _json.dumps(
            {
                "call_log": [
                    {"prompt_tokens": 20000, "tokens": 3000, "reasoning_tokens": 2500, "lines": 12},
                    {"prompt_tokens": 20500, "tokens": 400, "reasoning_tokens": 0},
                    {"error": "URLError: timed out", "lines": 12},
                ]
            }
        )
    )
    numbers = usage.from_translation(log)
    assert numbers == {"requests": 3, "prompt_tokens": 40500, "completion_tokens": 3400, "reasoning_tokens": 2500}
    usage.record(job, "translate:ru", lang="ru", **numbers)
    usage.record(job, "translate:ru", lang="ru", **{**numbers, "requests": 4})  # live update: same row
    assert LLMUsage.objects.count() == 1 and LLMUsage.objects.get().requests == 4

    roles = tmp_path / "roles_log.json"
    roles.write_text(
        _json.dumps(
            {
                "tries": [
                    {
                        "usage": {
                            "prompt_tokens": 18000,
                            "completion_tokens": 10000,
                            "completion_tokens_details": {"reasoning_tokens": 10000},
                        }
                    },
                    {"usage": {"prompt_tokens": 30000, "completion_tokens": 1900}},
                ]
            }
        )
    )
    usage.record(job, "cast", **usage.from_cast(roles))
    job.delete()
    rows = LLMUsage.objects.all()
    assert rows.count() == 2 and all(r.job_id is None and r.job_title == "Episode" for r in rows)  # history kept


@pytest.mark.django_db
def test_job_detail_shows_usage_and_cost(api, user):
    from django.test import override_settings as ovs

    from dubbing import usage

    job = make_job(user)
    usage.record(job, "cast", requests=2, prompt_tokens=1_000_000, completion_tokens=500_000, reasoning_tokens=400_000)
    usage.record(job, "translate:ru", lang="ru", requests=10, prompt_tokens=2_000_000, completion_tokens=1_000_000)
    r = api.get(f"/api/v1/dubbing/jobs/{job.uid}/")
    assert [u["step"] for u in r.data["llm_usage"]] == ["cast", "translate:ru"]
    assert r.data["llm_totals"]["completion_tokens"] == 1_500_000 and r.data["llm_totals"]["cost"] is None
    with ovs(DUBBING_LLM_PRICE_PROMPT_PER_M=0.5, DUBBING_LLM_PRICE_COMPLETION_PER_M=2.0, DUBBING_LLM_CURRENCY="USD"):
        r = api.get(f"/api/v1/dubbing/jobs/{job.uid}/")
    assert r.data["llm_totals"]["cost"] == 4.5 and r.data["currency"] == "USD"  # 3M x 0.5 + 1.5M x 2


@pytest.mark.django_db
def test_usage_report_groups_and_exports_csv(client, user, superuser):
    from dubbing import usage

    mine = make_job(user)
    Job.objects.filter(pk=mine.pk).update(media_seconds=1200)
    mine.refresh_from_db()
    usage.record(mine, "translate:ru", lang="ru", requests=5, prompt_tokens=100_000, completion_tokens=20_000)
    theirs = make_job(superuser)
    usage.record(theirs, "cast", requests=1, prompt_tokens=50_000, completion_tokens=5_000)

    client.force_login(user)
    r = client.get(reverse("dubbing:usage"))
    assert r.status_code == 200
    assert r.context["total"]["jobs"] == 1 and r.context["total"]["prompt_tokens"] == 100_000  # only own usage
    assert r.context["total"]["video_min"] == 20.0 and r.context["total"]["tokens_per_min"] == 6000
    csv_text = client.get(reverse("dubbing:usage"), {"format": "csv", "group": "day"}).content.decode()
    assert csv_text.splitlines()[0].startswith("period,user,jobs,video_min") and "alice0" in csv_text

    client.force_login(superuser)
    r = client.get(reverse("dubbing:usage"))
    assert r.context["total"]["jobs"] == 2 and r.context["total"]["requests"] == 6  # staff see everyone


# ---------------------------------------------------------------- parallel work


def test_step_graph_runs_independent_steps_side_by_side():
    keys = [k for k, _ in plan("uz", ["ru", "en"])]
    assert runner_mod.deps("stt", keys) == ["fetch", "separate"] and runner_mod.deps("separate", keys) == ["fetch"]
    assert set(runner_mod.deps("cast", keys)) == {"diarize", "separate"}
    assert runner_mod.deps("lines", keys) == ["cast"]  # the lines are built from the characters, not the voice groups
    assert set(runner_mod.deps("tts:en", keys)) == {"translate:en", "separate"}
    assert runner_mod.deps("translate:en", keys) == ["lines"]  # not after the other language
    assert set(runner_mod.deps("report", keys)) == {"mix:ru", "mix:en"}
    for k in keys:  # every dependency comes earlier in the plan: the graph has no cycles
        assert all(keys.index(d) < keys.index(k) for d in runner_mod.deps(k, keys))


@pytest.mark.django_db(transaction=True)
def test_parallel_run_overlaps_steps_and_keeps_order(user, tmp_path):
    """Real threads: languages translate side by side, a voiced language while the next one translates."""
    import threading

    job = make_job(user, targets=["ru", "en"])
    spans, lock = {}, threading.Lock()

    def stub(seconds):
        def run(step, logfile, lang):
            t0 = time.monotonic()
            time.sleep(seconds)
            with lock:
                spans[step.key] = (t0, time.monotonic())

        return run

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_PARALLEL_STEPS=True):
        r = fake_runner(job, tmp_path)
        for n in ["fetch", "separate", "stt", "diarize", "lines", "cast", "tts", "mix", "report"]:
            setattr(r, f"st_{n}", stub(0.3))
        r.st_translate = lambda step, logfile, lang: stub(0.2 if lang == "ru" else 1.2)(step, logfile, lang)
        assert r.run() == Job.State.DONE
    keys = [s.key for s in job.steps.order_by("order")]
    for k in keys:  # nothing started before what it needs had finished
        assert all(spans[d][1] <= spans[k][0] for d in runner_mod.deps(k, keys)), k
    overlap = lambda a, b: spans[a][0] < spans[b][1] and spans[b][0] < spans[a][1]  # noqa: E731
    assert spans["separate"][1] <= spans["stt"][0]  # speech is looked for on the voice stem too
    assert overlap("tts:ru", "translate:en") and overlap("translate:ru", "translate:en")


def test_resource_ledger_budget_and_dead_holders(tmp_path):
    import json as _json

    from dubbing import resources

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_GPU_BUDGET_GB=40, DUBBING_CPU_SLOTS=2):
        assert resources.try_acquire("gpu", 22, "a/separate")
        assert resources.try_acquire("gpu", 10, "b/tts")
        assert not resources.try_acquire("gpu", 10, "c/tts")  # 22 + 10 + 10 > 40
        resources.release("gpu", "a/separate")
        assert resources.try_acquire("gpu", 10, "c/tts")
        assert resources.try_acquire("cpu", 1, "a/mix") and resources.try_acquire("cpu", 1, "b/mix")
        assert not resources.try_acquire("cpu", 1, "c/mix")
        # a holder whose process died (crash, reboot) frees its share by itself
        ledger = tmp_path / "locks/resources.json"
        state = _json.loads(ledger.read_text())
        for h in state:
            h["pid"] = 999_999_999
        ledger.write_text(_json.dumps(state))
        assert resources.try_acquire("gpu", 40, "d/big") and resources.holders("gpu")[0]["owner"] == "d/big"
        resources.release("gpu", "d/big")
        assert resources.try_acquire("gpu", 100, "e/huge")  # more than the budget: runs alone instead of never


@pytest.mark.django_db
def test_step_waits_for_gpu_memory_and_says_so(user, tmp_path):
    from dubbing import resources

    job = make_job(user)
    step = job.steps.get(key="separate")
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_GPU_BUDGET_GB=40):
        assert resources.try_acquire("gpu", 38, "Other video/abc/tts:en")  # 38 + Demucs 4 > 40
        r = fake_runner(job, tmp_path)
        polls = {"n": 0}

        def fake_sleep(_s):
            polls["n"] += 1
            if polls["n"] == 2:  # the other job finishes
                resources.release("gpu", "Other video/abc/tts:en")

        with mock.patch("dubbing.resources.time.sleep", fake_sleep):
            r.step_thread(step)
    step.refresh_from_db()
    assert "GPU memory" in step.log_tail and "Other video" in step.log_tail
    assert resources.holders("gpu") == []  # given back after the step


@pytest.mark.django_db
def test_job_message_delivered_twice_runs_once(user):
    from dubbing import tasks

    job = make_job(user)
    with mock.patch.object(runner_mod.Runner, "run", return_value=Job.State.DONE) as run:
        assert tasks.run_job(job.pk) == Job.State.DONE
        assert tasks.run_job(job.pk) == Job.State.RUNNING  # the duplicate finds it taken
    assert run.call_count == 1


def _slots(tmp_path, *weights):
    import sys

    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not (scripts / "glm_client.py").exists():  # the Docker test image holds backend/ only
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    sys.path.insert(0, str(scripts))
    import glm_client

    return [glm_client.Slots(tmp_path, weight=w) for w in weights]


def _busy(tmp_path):
    """Requests in flight now: by run and by key."""
    from collections import Counter

    held = json.loads((tmp_path / "glm_shares.json").read_text())["inflight"]
    return Counter(h["run"] for h in held), Counter(h["key"] for h in held)


def _load(tmp_path, runs, seconds=1.2, n_keys=3):
    """Every run always has more requests than slots; returns the last state seen while they all run."""
    import threading

    stop, peak = threading.Event(), [0]

    def work(slots, i):
        while not stop.is_set():
            slots.acquire(f"r{i}", 1.0, poll=0.002, n_keys=n_keys)
            time.sleep(0.05)
            slots.release(f"r{i}")

    threads = [threading.Thread(target=work, args=(s, i)) for s in runs for i in range(8 * n_keys)]
    for t in threads:
        t.start()
    seen, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(0.02)
        by_run, by_key = _busy(tmp_path)
        peak[0] = max(peak[0], *by_key.values()) if by_key else peak[0]
        seen.append([by_run[s.run] for s in runs])
    stop.set()
    for t in threads:
        t.join()
    seen = seen[len(seen) // 3 :]
    return [sum(x[i] for x in seen) / len(seen) for i in range(len(runs))], peak[0]


@pytest.mark.parametrize(
    ("weights", "parts"),
    [((1,), (24,)), ((1, 1), (12, 12)), ((1, 1, 1), (8, 8, 8)), ((1, 1, 1, 1), (6, 6, 6, 6)), ((1.5, 0.5), (18, 6))],
)
def test_glm_translations_divide_the_slots_of_all_keys(tmp_path, weights, parts):
    """3 keys = 24 requests at once: one translation takes all, two 12 each, ... or as the sliders say."""
    mean, peak = _load(tmp_path, _slots(tmp_path, *weights))
    assert peak <= 8  # never more on one key
    total = sum(mean)
    assert total > 17  # the slots do not idle
    for got, part in zip(mean, parts, strict=True):
        assert got / total == pytest.approx(part / 24, abs=0.1), mean


def test_glm_free_slots_go_to_whoever_needs_them(tmp_path):
    """A translation that needs little leaves its slots to the other; one that starts later gets the next free slot;
    even the smallest part moves; a key set aside is not used, all set aside: the one back first."""
    import threading

    big, late, tiny = _slots(tmp_path, 1, 1, 0.01)
    for i in range(24):  # alone: everything, 8 a key
        assert big.acquire(f"b{i}", 1.0, poll=0.01, n_keys=3)[0] < 1
    assert set(_busy(tmp_path)[1].values()) == {8}
    got = []

    def ask(slots, name):
        slots.acquire(name, 9.0, poll=0.01, n_keys=3)
        got.append(name)

    waiting = [threading.Thread(target=ask, args=a) for a in ((big, "b24"), (late, "late"), (tiny, "tiny"))]
    for t in waiting:
        t.start()
    time.sleep(0.1)
    assert got == []  # 24 are out: nobody goes over the limit
    for i in range(3):
        big.release(f"b{i}")
        time.sleep(0.1)
    for t in waiting:
        t.join(5)
    assert sorted(got[:2]) == ["late", "tiny"] and got[2] == "b24"

    (tmp_path / "glm_shares.json").unlink()
    big.block(0, 60)
    keys = [big.acquire(f"k{i}", 1.0, poll=0.01, n_keys=3)[1] for i in range(16)]
    assert sorted(keys) == [1] * 8 + [2] * 8
    for i in range(16):
        big.release(f"k{i}")
    big.block(1, 30)
    big.block(2, 90)
    assert big.acquire("last", 1.0, poll=0.01, n_keys=3)[1] == 1


@pytest.mark.django_db
def test_language_shares_of_a_job(api, user, no_queue, tmp_path):
    body = {"src_lang": "uz", "target_langs": ["ru", "en"], "source_url": "https://youtu.be/x"}
    for bad in ({"ru": 100}, {"ru": 60, "en": 30}, {"ru": 50, "kk": 50}, {"ru": 100, "en": 0}):
        r = api.post("/api/v1/dubbing/jobs/", {**body, "lang_shares": bad}, format="json")
        assert r.status_code == 400 and "lang_shares" in r.data, bad
    r = api.post("/api/v1/dubbing/jobs/", {**body, "lang_shares": {"ru": 75, "en": 25}}, format="json")
    assert r.status_code == 201 and r.data["lang_shares"] == {"ru": 75, "en": 25}
    job = Job.objects.get(uid=r.data["uid"])
    assert job.lang_share("ru") == 75
    even = make_job(user, targets=["ru", "en", "kk", "tr"])
    assert even.lang_share("kk") == 25

    def command(job, lang):
        with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_LLM_SLOTS=24):
            run = runner_mod.Runner(job)
            run.DUB = tmp_path
            run.spk_words = tmp_path / "words.json"
            (tmp_path / f"translate_glm_{lang}_log.json").unlink(missing_ok=True)

            def sh(cmd, step, logfile, env=None):
                (tmp_path / f"translate_glm_{lang}_log.json").write_text('{"failed": 0}')
                calls.append(([str(c) for c in cmd], env))

            calls = []
            with (
                mock.patch.object(run, "sh", sh),
                mock.patch.object(run, "record_translation_usage"),
                mock.patch.object(runner_mod, "llm_up", return_value=True),
            ):
                run.st_translate(None, None, lang)
        cmd, env = calls[0]
        return cmd[cmd.index("--workers") + 1], cmd[cmd.index("--slots") + 1], env["GLM_WEIGHT"]

    assert command(job, "ru") == ("24", "18", "1.500")
    assert command(job, "en") == ("24", "6", "0.500")
    assert command(even, "kk") == ("24", "6", "1.000")


@pytest.mark.django_db
def test_failed_language_does_not_stop_the_other(user, tmp_path):
    job = make_job(user, targets=["ru", "en"])

    def translate(step, logfile, lang):
        if lang == "en":
            raise runner_mod.InputError("broken")

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        assert fake_runner(job, tmp_path, translate=translate).run() == Job.State.FAILED
    state = dict(job.steps.values_list("key", "state"))
    assert state["mix:ru"] == JobStep.State.DONE and state["translate:en"] == JobStep.State.FAILED
    assert state["tts:en"] == state["report"] == JobStep.State.PENDING


# ---------------------------------------------------------------- disk space and job sizes


def test_dir_bytes_counts_files_and_tolerates_missing(tmp_path):
    from dubbing import host

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.wav").write_bytes(b"0" * 1000)
    (tmp_path / "y.json").write_bytes(b"0" * 24)
    assert host.dir_bytes(tmp_path) == 1024
    assert host.dir_bytes(tmp_path / "missing") == 0


@pytest.mark.django_db
def test_runner_measures_the_work_folder_after_steps(user, tmp_path):
    job = make_job(user)

    def fetch(step, logfile, lang):
        (r.C / "source.mp4").write_bytes(b"0" * 5000)

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = fake_runner(job, tmp_path, fetch=fetch)
        assert r.run() == Job.State.DONE
    job.refresh_from_db()
    assert job.work_bytes >= 5000


@pytest.mark.django_db(transaction=True)
def test_job_data_size_and_host_disk_in_api_and_websocket(api, user, tmp_path):
    from django.core.cache import cache

    from asgiref.sync import async_to_sync
    from channels.testing import WebsocketCommunicator

    from dubbing import host
    from dubbing.consumers import JobsConsumer
    from dubbing.models import JobOutput

    job = make_job(user)
    Job.objects.filter(pk=job.pk).update(work_bytes=3 * 2**30, source_bytes=2**30)
    JobOutput.objects.create(job=job, kind="video", lang="ru", file="dubbing/x.mp4", size=2**30)
    page = api.get("/api/v1/dubbing/jobs/").data
    rows = page["results"] if isinstance(page, dict) else page
    assert rows[0]["data_bytes"] == 5 * 2**30  # work folder + results + the uploaded original
    d = api.get(f"/api/v1/dubbing/jobs/{job.uid}/").data
    assert d["work_bytes"] == 3 * 2**30 and d["source_bytes"] == 2**30

    cache.clear()
    assert api.get("/api/v1/dubbing/host/").data is None  # no GPU worker reporting yet
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_MIN_FREE_GB=10**9):
        stats = host.publish()
    assert stats["total"] > stats["free"] > 0 and stats["low"] is True  # under twice the minimum
    assert api.get("/api/v1/dubbing/host/").data["free"] == stats["free"]

    async def scenario():
        comm = WebsocketCommunicator(JobsConsumer.as_asgi(), "/ws/dubbing/")
        comm.scope["user"] = user
        connected, _ = await comm.connect()
        assert connected
        assert (await comm.receive_json_from())["type"] == "jobs"
        h = await comm.receive_json_from()
        assert h["type"] == "host" and h["host"]["free"] == stats["free"]
        await comm.disconnect()

    async_to_sync(scenario)()


@pytest.mark.django_db
def test_disk_report_splits_studio_data_and_leftovers_of_deleted_jobs(user, tmp_path):
    from django.core.cache import cache

    from dubbing import host

    runs = tmp_path / "runs"
    job = make_job(user)
    live = runs / f"studio_{job.uid.hex[:12]}"
    live.mkdir(parents=True)
    (live / "a.wav").write_bytes(b"0" * 3000)
    (runs / "studio_0123456789ab").mkdir()
    (runs / "studio_0123456789ab" / "b.wav").write_bytes(b"0" * 7000)  # its job was deleted
    Job.objects.filter(pk=job.pk).update(work_dir=str(live), source_bytes=500)
    cache.clear()
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        host.refresh_jobs()
        stats = host.publish()
    assert stats["orphans"] == 7000  # what `make gpu-cleanup delete` would free
    assert stats["studio"] == 3000 + 500  # the job's work folder + its uploaded original


@pytest.mark.django_db
def test_work_folders_of_deleted_jobs_are_removed_by_the_gpu_worker(user, tmp_path):
    import os

    from dubbing import host

    runs = tmp_path / "runs"
    job = make_job(user)
    old = time.time() - 3600

    def folder(name, age=old):
        d = runs / name
        d.mkdir(parents=True)
        (d / "x.wav").write_bytes(b"0" * 100)
        os.utime(d, (age, age))
        return d

    mine = folder(f"studio_{job.uid.hex[:12]}")  # the job still exists
    gone = folder("studio_aaaaaaaaaaaa")  # deleted in the studio an hour ago
    fresh = folder("studio_bbbbbbbbbbbb", age=time.time())  # changed a moment ago: waits for the grace period
    legacy = folder("studio_0123456789")  # the older FastAPI studio's 10-char ids: not ours
    elsewhere = folder("elsewhere")
    (runs / "studio_cccccccccccc").symlink_to(elsewhere)  # never followed
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_ORPHAN_GRACE_MIN=10):
        removed = host.cleanup_orphans()
    assert [p for p, _ in removed] == [str(gone)] and not gone.exists()
    assert mine.exists() and fresh.exists() and legacy.exists() and elsewhere.exists()
    assert (runs / "studio_cccccccccccc").is_symlink()


# --- the "by the video's YouTube captions" version --------------------------------------------------------------


def test_create_with_captions_needs_a_youtube_link(api, no_queue, django_capture_on_commit_callbacks):
    with django_capture_on_commit_callbacks(execute=True):
        ok = api.post(
            "/api/v1/dubbing/jobs/",
            {"src_lang": "en", "target_langs": ["ru"], "source_url": "https://youtu.be/x", "use_captions": True},
            format="json",
        )
    assert ok.status_code == 201, ok.data
    assert Job.objects.get(uid=ok.data["uid"]).use_captions and ok.data["use_captions"] is True
    bad = api.post(
        "/api/v1/dubbing/jobs/",
        {"src_lang": "en", "target_langs": ["ru"], "source_url": "https://example.com/v", "use_captions": True},
        format="json",
    )
    assert bad.status_code == 400 and "use_captions" in bad.data
    plain = api.post(
        "/api/v1/dubbing/jobs/",
        {"src_lang": "en", "target_langs": ["ru"], "source_url": "https://youtu.be/y"},
        format="json",
    )
    assert plain.status_code == 201 and plain.data["use_captions"] is False  # our own recognition by default


def test_captions_version_of_a_finished_youtube_job(api, user, no_queue, django_capture_on_commit_callbacks):
    job = make_job(
        user,
        src_lang="en",
        targets=["ru", "uz"],
        source_url="https://www.youtube.com/watch?v=abc",
        title="Episode 2",
        state=Job.State.DONE,
    )
    assert api.get(f"/api/v1/dubbing/jobs/{job.uid}/").data["can_captions"] is True
    with django_capture_on_commit_callbacks(execute=True):
        r = api.post(f"/api/v1/dubbing/jobs/{job.uid}/captions/")
    assert r.status_code == 201, r.data
    new = Job.objects.get(uid=r.data["uid"])
    assert new.parent == job and new.use_captions and new.state == Job.State.QUEUED
    assert (new.source_url, new.src_lang, new.target_langs, new.title) == (
        job.source_url,
        "en",
        ["ru", "uz"],
        "Episode 2",
    )
    assert r.data["parent"] == str(job.uid) and r.data["can_captions"] is False
    no_queue.assert_called_once()
    job.refresh_from_db()
    assert job.state == Job.State.DONE  # the original stays as it was


@pytest.mark.django_db
@pytest.mark.parametrize(
    "kw",
    [
        {"source_url": "https://example.com/v", "state": Job.State.DONE},  # not YouTube
        {"source_url": "https://youtu.be/x", "state": Job.State.RUNNING},  # not finished
        {"source_url": "https://youtu.be/x", "state": Job.State.DONE, "use_captions": True},  # already the captions one
    ],
)
def test_captions_version_refused(api, user, no_queue, kw):
    job = make_job(user, src_lang="en", **kw)
    r = api.post(f"/api/v1/dubbing/jobs/{job.uid}/captions/")
    assert r.status_code == 400
    assert Job.objects.count() == 1 and not no_queue.called


@pytest.mark.django_db
def test_version_starts_from_the_parents_work(user, tmp_path):
    """The captions version takes the original's media, recognition, diarization, lines and stems (media as hard
    links), but not its translations, voicing or the cast's token log."""
    parent = make_job(user, src_lang="en", source_url="https://youtu.be/x", state=Job.State.DONE)
    child = make_job(user, src_lang="en", source_url="https://youtu.be/x", use_captions=True, parent=parent)
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        p = runner_mod.Runner(parent)
        for f, body in [
            ("content/source.mp4", "video"),
            ("content/audio_16k.wav", "wav"),
            ("content/words_qwen3.json", "[]"),
            ("diar_results/offline/x/speaker_words_qwen3.json", "[]"),
            ("dub/manifest.json", "{}"),
            ("dub/roles.json", "{}"),
            ("dub/line_moves.json", "{}"),
            ("dub/line_cast.json", "{}"),
            ("dub/roles_log.json", "{}"),
            ("dub/voiceprints.json", "{}"),
            ("dub/stems/vocals_16k.wav", "v"),
            ("dub/translate_glm_ru_log.json", "{}"),
            ("dub/tts/ru/L001.wav", "t"),
        ]:
            path = p.J / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
        c = runner_mod.Runner(child)
        c.seed_from_parent()
        assert c.media() and (c.J / "content/words_qwen3.json").exists()
        assert (c.J / "diar_results/offline/x/speaker_words_qwen3.json").exists()
        for f in ("manifest.json", "roles.json", "voiceprints.json", "line_cast.json", "stems/vocals_16k.wav"):
            assert (c.DUB / f).exists(), f
        for f in ("roles_log.json", "translate_glm_ru_log.json", "tts"):
            assert not (c.DUB / f).exists(), f
        assert (c.J / "content/source.mp4").stat().st_ino == (p.J / "content/source.mp4").stat().st_ino  # a hard link
        assert (c.DUB / "manifest.json").stat().st_ino != (p.DUB / "manifest.json").stat().st_ino  # a real copy
        # the original was recognised by the engine English had before: the version goes on with those words
        assert c.asr == "qwen3" and c.spk_words.name == "speaker_words_qwen3.json"


# --- speech recognition engines ---------------------------------------------------------------------------------


def test_asr_name_keeps_the_words_of_an_earlier_engine(tmp_path):
    from dubbing.languages import asr_name

    assert asr_name("en", tmp_path) == "cohere"  # a new English job: Cohere Transcribe 2.0
    (tmp_path / "words_qwen3.json").write_text("[]")
    assert asr_name("en", tmp_path) == "qwen3"  # recognised before the change: no new recognition on resume
    (tmp_path / "words_cohere.json").write_text("[]")
    assert asr_name("en", tmp_path) == "cohere"
    assert asr_name("uz", tmp_path) == "ovoz" and asr_name("ru", tmp_path) == "qwen3"


@pytest.mark.django_db
def test_english_stt_runs_whisper_then_cohere(user, tmp_path):
    """English: Whisper's words first (they mark phrases Cohere may skip), then Cohere with them and the voice stem."""
    job = make_job(user, src_lang="en")
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(job)
        r.C.mkdir(parents=True)
        (r.C / "segments.json").write_text("[]")
        (r.DUB / "stems").mkdir(parents=True)
        (r.DUB / "stems/vocals_16k.wav").write_text("v")
        cmds = []

        def sh(cmd, step, logfile, env=None):
            cmds.append([str(c) for c in cmd])
            name = "words_whisper.json" if "asr_words_intl.py" in cmds[-1][1] else "words_cohere.json"
            (r.C / name).write_text("[]")

        r.sh, r.need_gpu, r.fw_env = sh, mock.Mock(), dict  # fw_env: the CUDA libraries of envs/fw (none here)
        r.st_stt(job.steps.get(key="stt"), tmp_path / "stt.log", None)
    assert len(cmds) == 2
    assert cmds[0][0].endswith("envs/fw/bin/python") and cmds[0][cmds[0].index("--engine") + 1] == "whisper"
    assert cmds[1][0].endswith("envs/cohere/bin/python") and cmds[1][1].endswith("asr_words_cohere.py")
    assert cmds[1][cmds[1].index("--alt") + 1].endswith("words_whisper.json")
    assert cmds[1][cmds[1].index("--stem") + 1].endswith("vocals_16k.wav")


# --- our recognition AND a version by the YouTube captions -------------------------------------------------------


def test_create_with_a_captions_version_too(api, no_queue, django_capture_on_commit_callbacks):
    """The form's checkbox: our job as usual (our recognition), the captions version comes when it is done."""
    with django_capture_on_commit_callbacks(execute=True):
        r = api.post(
            "/api/v1/dubbing/jobs/",
            {"src_lang": "en", "target_langs": ["ru"], "source_url": "https://youtu.be/x", "captions_version": True},
            format="json",
        )
    assert r.status_code == 201, r.data
    job = Job.objects.get(uid=r.data["uid"])
    assert job.captions_version and not job.use_captions and Job.objects.count() == 1
    assert r.data["captions_version"] is True and r.data["captions_child"] is None and r.data["can_captions"] is False
    bad = api.post(
        "/api/v1/dubbing/jobs/",
        {"src_lang": "en", "target_langs": ["ru"], "source_url": "https://example.com/v", "captions_version": True},
        format="json",
    )
    assert bad.status_code == 400 and "captions_version" in bad.data


@pytest.mark.django_db
def test_finished_job_makes_its_captions_version_once(user, tmp_path, django_capture_on_commit_callbacks):
    job = make_job(user, src_lang="en", source_url="https://youtu.be/x", captions_version=True, title="E2")
    plain = make_job(user, src_lang="en", source_url="https://youtu.be/y")
    with (
        override_settings(DUBBING_BENCH_DIR=str(tmp_path)),
        mock.patch("dubbing.tasks.enqueue") as enqueue,
        django_capture_on_commit_callbacks(execute=True),
    ):
        assert fake_runner(job, tmp_path).run() == Job.State.DONE
        assert fake_runner(plain, tmp_path).run() == Job.State.DONE
        job.steps.update(state=JobStep.State.PENDING)
        assert fake_runner(job, tmp_path).run() == Job.State.DONE  # done again (resumed): no second version
    versions = list(job.versions.all())
    assert len(versions) == 1 and not plain.versions.exists()
    v = versions[0]
    assert v.use_captions and not v.captions_version and v.state == Job.State.QUEUED
    assert (v.title, v.src_lang, v.target_langs, v.owner) == ("E2", "en", ["ru"], user)
    enqueue.assert_called_once_with(v)


@pytest.mark.django_db
def test_captions_button_hidden_once_the_version_exists(api, user, no_queue):
    job = make_job(user, src_lang="en", source_url="https://youtu.be/x", state=Job.State.DONE)
    child = make_job(user, src_lang="en", source_url="https://youtu.be/x", use_captions=True, parent=job)
    d = api.get(f"/api/v1/dubbing/jobs/{job.uid}/").data
    assert d["can_captions"] is False and d["captions_child"] == str(child.uid)
    r = api.post(f"/api/v1/dubbing/jobs/{job.uid}/captions/")
    assert r.status_code == 400 and Job.objects.count() == 2


@pytest.mark.django_db
def test_live_updates_can_send_a_version_job(user):
    """The WebSocket consumer sends serializer data through plain json.dumps: a version (parent set) must encode."""
    import json

    from dubbing.serializers import JobDetailSerializer, JobListSerializer

    job = make_job(user, src_lang="en", source_url="https://youtu.be/x", state=Job.State.DONE, captions_version=True)
    child = make_job(user, src_lang="en", source_url="https://youtu.be/x", use_captions=True, parent=job)
    jobs = Job.objects.select_related("parent").prefetch_related("versions")
    data = json.loads(json.dumps(JobListSerializer(jobs, many=True).data))
    by_uid = {d["uid"]: d for d in data}
    assert by_uid[str(child.uid)]["parent"] == str(job.uid) and by_uid[str(job.uid)]["captions_child"] == str(child.uid)
    json.dumps(JobDetailSerializer(child).data)


@pytest.mark.django_db
def test_captions_version_without_captions_stops_with_a_clear_error(user, tmp_path):
    """No captions in the original language: the version fails instead of quietly using our recognition's text."""
    job = make_job(user, src_lang="en", source_url="https://youtu.be/x", use_captions=True)
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(job)
        r.C.mkdir(parents=True)
        r.DUB.mkdir(parents=True)
        (r.DUB / "manifest.json").write_text('{"lines": []}')
        r.fetch_captions = mock.Mock()  # the site has none
        r.sh = mock.Mock()
        with pytest.raises(runner_mod.StepError, match="no YouTube captions"):
            r.st_lines(job.steps.get(key="lines"), tmp_path / "lines.log", None)
    r.fetch_captions.assert_called_once()  # tried again before giving up
    assert not any("dub_captions.py" in str(c) for c in r.sh.call_args_list)


@pytest.mark.django_db
def test_diarize_checks_voice_turns_once(user, tmp_path):
    """After the diarization (also on a job diarized before this pass existed) the voice-turns pass runs once."""
    job = make_job(user, src_lang="en")
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(job)
        r.spk_words.parent.mkdir(parents=True)
        r.spk_words.write_text("[]")  # diarized already
        cmds = []

        def sh(cmd, step, logfile, env=None):
            cmds.append([str(c) for c in cmd])
            (r.spk_words.parent / "voice_turns.json").write_text("{}")

        r.sh, r.need_gpu = sh, mock.Mock()
        step = job.steps.get(key="diarize")
        r.st_diarize(step, tmp_path / "d.log", None)
        r.st_diarize(step, tmp_path / "d.log", None)
    assert len(cmds) == 1 and cmds[0][0].endswith("envs/nemotron/bin/python")
    assert cmds[0][1].endswith("diar_voice_turns.py") and cmds[0][2] == str(r.spk_words)
    assert cmds[0][3].endswith("stems/vocals_16k.wav")


@pytest.mark.django_db
@pytest.mark.parametrize("early", [False, True])
def test_cast_runs_once_before_the_lines(user, tmp_path, early):
    """The cast names the speaker of every phrase, once; an older job stopped between its lines and its cast gets its
    lines built again from the characters."""
    job = make_job(user, src_lang="en")
    with (
        override_settings(DUBBING_BENCH_DIR=str(tmp_path)),
        mock.patch("dubbing.runner.llm_up", return_value=True),
    ):
        r = runner_mod.Runner(job)
        r.DUB.mkdir(parents=True)
        r.C.mkdir(parents=True)
        (r.C / "source.info.json").write_text("{}")
        (r.C / "source.mp4").write_bytes(b"")
        if early:
            (r.DUB / "manifest.json").write_text("{}")
        cmds = []

        def sh(cmd, step, logfile, env=None):
            cmds.append(Path(str(cmd[1])).name)
            assert cmd[cmd.index("--video") + 1] == r.C / "source.mp4"  # a frame per phrase shows who speaks
            for f in ("roles.json", "line_cast.json"):
                (r.DUB / f).write_text("{}")

        r.sh, r.changed, r.st_lines = sh, mock.Mock(), mock.Mock()
        step = job.steps.get(key="cast")
        r.st_cast(step, tmp_path / "c.log", None)
        r.st_cast(step, tmp_path / "c.log", None)
        assert cmds == ["dub_line_cast.py"]
        assert r.st_lines.call_count == int(early) and not (r.DUB / "manifest.json").exists()


@pytest.mark.django_db
def test_an_older_cast_is_kept(user, tmp_path):
    job = make_job(user, src_lang="en")
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(job)
        r.DUB.mkdir(parents=True)
        (r.DUB / "roles.json").write_text("{}")
        r.sh = mock.Mock()
        r.st_cast(job.steps.get(key="cast"), tmp_path / "c.log", None)
    assert not r.sh.called


def test_llm_probe_sends_the_key(tmp_path, monkeypatch):
    """The probe is a normal request of the key's owner, not a 401 every minute."""
    (tmp_path / "llm_url").write_text("https://llm.example/v1\n")
    (tmp_path / "llm_key").write_text("from-file\n")
    seen = []

    def urlopen(req, timeout):
        seen.append(req.get_header("Authorization"))
        return mock.MagicMock()

    monkeypatch.setattr(runner_mod.urllib.request, "urlopen", urlopen)
    with override_settings(DUBBING_LLM_URL_FILE=str(tmp_path / "llm_url")):
        monkeypatch.setenv("GLM_KEYS", " k1 , k2")
        assert runner_mod.llm_up()
        monkeypatch.delenv("GLM_KEYS")
        assert runner_mod.llm_up()
        (tmp_path / "llm_key").unlink()
        assert runner_mod.llm_up()
    assert seen == ["Bearer k1", "Bearer from-file", None]


# --- who says every phrase (gpu/scripts/dub_line_cast.py) --------------------------------------------------------


@pytest.fixture
def line_cast(monkeypatch):
    import importlib

    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.exists():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("dub_line_cast")


def _words(*items):
    """(speaker, start, "words of a phrase") -> words 0.3 s long, one after another."""
    out = []
    for spk, start, text in items:
        for i, w in enumerate(text.split()):
            out.append({"word": w, "speaker": spk, "start": start + 0.3 * i, "end": start + 0.3 * i + 0.28})
    return out


def test_phrases_split_at_sentences_groups_and_pauses(line_cast):
    ph = line_cast.phrases(
        _words(("SPK_06", 0, "He saw it. Father, who? Owen. He's"), ("SPK_04", 2.2, "here."), ("SPK_04", 9, "My son"))
    )
    assert [" ".join(w["word"] for w in u) for u in ph] == [
        "He saw it.",
        "Father, who?",
        "Owen.",
        "He's",
        "here.",
        "My son",
    ]


def test_a_short_pause_after_a_comma_splits(line_cast):
    """ "...and I'll kill her, | Mom." 0.27 s apart: the monster and the son were one phrase in one voice."""
    w = _words(("SPK_00", 0, "and I'll kill her,"), ("SPK_00", 1.45, "Mom."), ("SPK_00", 3, "No, no"))
    assert [" ".join(x["word"] for x in u) for u in line_cast.phrases(w)] == ["and I'll kill her,", "Mom.", "No, no"]


def test_looks_asks_again_and_survives_a_model_without_eyes(line_cast, monkeypatch):
    import threading
    import urllib.error

    ph = line_cast.phrases(_words(*[("SPK_00", 3 * i, "One two.") for i in range(20)]))
    monkeypatch.setattr(line_cast, "frame", lambda video, u: None if u[0]["start"] == 57 else "data:,")
    asked = []

    def request(messages, what, max_tokens):
        ns = [int(p["text"].split()[1][:-1]) for p in messages[0]["content"][1:] if p["type"] == "text"]
        asked.append(ns)
        return None if len(asked) == 1 else {str(n): {"who": "a monster", "mouth_open": n % 2} for n in [*ns, 99]}

    monkeypatch.setattr(line_cast, "WORKERS", 1)
    saved = {}
    have = line_cast.looks(ph, "v.mp4", saved, request, " ", threading.Lock())
    assert sorted(map(int, have)) == list(range(1, 20))  # the failed request was asked again; 20 has no picture
    assert have["1"] == "a monster, mouth open" and have["2"] == "a monster, mouth closed" and saved["looks"] is have
    n = len(asked)
    line_cast.looks(ph, "v.mp4", saved, request, " ", threading.Lock())
    assert len(asked) == n  # nothing is asked twice

    def blind(messages, what, max_tokens):
        raise urllib.error.HTTPError("u", 400, "no images", {}, None)

    assert line_cast.looks(ph, "v.mp4", {}, blind, " ", threading.Lock()) == {}

    def down(messages, what, max_tokens):
        raise urllib.error.URLError("no connection")

    with pytest.raises(urllib.error.URLError):  # the server went away: the step stops and continues later
        line_cast.looks(ph, "v.mp4", {}, down, " ", threading.Lock())


def test_blocks_cover_every_phrase_once(line_cast):
    for n in (1, 5, 69, 71, 140, 423, 1000):
        ph = line_cast.phrases(_words(*[("SPK_00", i * (2 if i % 7 else 2.5), "One two.") for i in range(n)]))
        bs = line_cast.blocks(ph)
        assert [i for a, b in bs for i in range(a, b + 1)] == list(range(1, n + 1))
        assert all(b - a + 1 <= 1.5 * line_cast.BLOCK for a, b in bs)


def test_expand_takes_only_known_characters_and_its_own_numbers(line_cast):
    ids = {"A", "B", "XM"}
    assert line_cast.expand("9A 10-12B, 13: XM 14Q 15-99A", ids, 10, 16) == {
        10: "B",
        11: "B",
        12: "B",
        13: "XM",
        15: "A",
        16: "A",
    }


def test_majority_then_voice_then_voice_group(line_cast):
    pytest.importorskip("numpy")
    who, votes = line_cast.majority([{"1": "A", "2": "A", "3": "B"}, {"1": "A", "2": "B"}, {"1": "A", "2": "B"}])
    assert who == {1: "A", 2: "B", 3: "B"}
    prints = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0]}
    assert line_cast.by_voice(who, votes, prints) == {2: "A"}  # two of three said B, the voice is clearly A's
    assert line_cast.by_voice(who, votes, {}) == {}
    ph = line_cast.phrases(_words(("SPK_00", 0, "a."), ("SPK_01", 1, "b."), ("SPK_01", 2, "c."), ("SPK_07", 3, "d.")))
    assert line_cast.fill({1: "A", 2: "B"}, ph) == ({1: "A", 2: "B", 3: "B", 4: "B"}, [3, 4])


def test_a_phrase_that_sounds_like_a_main_character_is_his(line_cast):
    """All the answers followed the frame (it showed the listener): the voice and the pitch give the phrase back."""
    pytest.importorskip("numpy")
    a, b, c = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    who, prints, pitch = {}, {}, []
    for ch, v, hz, n in (("A", a, 120, 20), ("B", b, 220, 20), ("C", c, 90, 4), ("D", a, 120, 2)):
        for _ in range(n):
            who[len(who) + 1], prints[len(prints) + 1] = ch, v
            pitch.append(hz)
    ph = line_cast.phrases(_words(*[("SPK_00", 3 * i, "One two three four.") for i in range(60)]))
    votes = {i: ["A"] * 3 for i in range(1, 61)}  # by_ear only asks whether the answers agree
    assert line_cast.by_ear(who, votes, prints, ph, pitch + [None] * 14) == {}  # everybody sounds like himself
    # (D, a bit part of two phrases, has A's voice: too few phrases to say what his own voice is)

    def moved(ch, voice, hz, crowd=(), short=False, numbers=(47,)):
        w, p, hzs = dict(who), dict(prints), pitch + [None] * 14
        for i in numbers:
            w[i], p[i], hzs[i - 1] = ch, voice, hz
        some = [u[:2] if short and n in numbers else u for n, u in enumerate(ph, 1)]
        return line_cast.by_ear(w, votes, p, some, hzs, crowd)

    assert moved("B", a, 125) == {47: "A"}  # given to B, but it is A's voice at A's pitch
    assert moved("B", a, 190) == {}  # a pitch far from A's: the fingerprint alone does not move it
    assert moved("B", a, 125, short=True) == {}  # too short to trust its fingerprint
    assert moved("XM", a, 125, crowd={"XM"}) == {}  # "another man" is not one voice
    # four of C's eight phrases are A's: without them C's voice is his own, and they go back to A
    assert moved("C", a, 118, numbers=(47, 48, 49, 50)) == dict.fromkeys((47, 48, 49, 50), "A")


def test_bit_parts_get_one_voice_per_voice_group(line_cast):
    """ "Another man" of two voice groups is two people; characters never share a name (the voicing pools by it)."""
    ph = line_cast.phrases(
        _words(("SPK_00", 0, "a b c d."), ("SPK_01", 2, "b."), ("SPK_02", 3, "c."), ("SPK_02?", 4, "d."))
    )
    cast = line_cast.clean_cast(
        [{"id": "a", "name": "Owen, the Captain", "role": "hero", "gender": "man"}, {"id": "1"}]
    )
    who, cast = line_cast.split_others({1: "A", 2: "XM", 3: "XM", 4: "XM"}, ph, cast + line_cast.OTHER)
    assert who == {1: "A", 2: "XM@SPK_01", 3: "XM@SPK_02", 4: "XM@SPK_02"}
    labels = line_cast.labels_of(who, ph)
    roles = line_cast.describe(cast, labels)
    assert labels["A"] == "CHR_01" and roles["CHR_01"] == "Owen the Captain, hero, a man"
    names = [r.split(",")[0] for r in roles.values()]
    assert sorted(names) == ["Another man", "Another man 2", "Owen the Captain"]


def test_bit_parts_sorted_by_person(line_cast):
    """The monster and a man in the crowd share a voice group but not a voice; a named character's phrase stays his."""
    ph = line_cast.phrases(_words(*[("SPK_00", i, "a.") for i in range(6)]))
    cast = [{"id": "A", "name": "Owen", "role": "hero", "gender": "man"}, {"id": "B", "name": "Man in the crowd"}]
    cast = line_cast.clean_cast(cast) + line_cast.OTHER
    who = {1: "XM", 2: "A", 3: "B", 4: "XM", 5: "XM", 6: "B"}
    people = [
        {"name": "Monster", "gender": "man", "phrases": "1-2 4"},
        {"name": "Man with a phone", "gender": "man", "phrases": "3-4"},
        {"name": "Nobody", "phrases": "2"},
    ]
    who, cast = line_cast.split_others(who, ph, cast, people)
    assert who == {1: "P@1", 2: "A", 3: "P@2", 4: "P@1", 5: "XM@SPK_00", 6: "B@SPK_00"}
    names = [r.split(",")[0] for r in line_cast.describe(cast, line_cast.labels_of(who, ph)).values()]
    assert sorted(names) == ["Another man", "Man in the crowd", "Man with a phone", "Monster", "Owen"]


# --- voice / background in constant memory (gpu/scripts/dub_separate.py) ----------------------------------------


@pytest.fixture
def separate(monkeypatch):
    import importlib

    pytest.importorskip("numpy")  # not a backend dependency: uv run --with numpy pytest -k separate
    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not (scripts / "dub_separate.py").exists():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("dub_separate")


@pytest.mark.parametrize("n", [500, 4000, 9000, 100_003])  # shorter than a segment, one segment, uneven tails
def test_separate_streams_the_same_stems_as_the_whole_track(separate, n):
    """stream_bag, piece by piece, equals the overlap-add done over the whole track at once (demucs.apply_model)."""
    import numpy as np

    seg, stride, shifts = 4000, 3000, [0, 700, separate.MAX_SHIFT]
    weights = [[1, 0], [0, 1], [2, 1]]
    x = np.random.default_rng(n).normal(size=(2, n)).astype(np.float32)
    ramp = np.linspace(0.5, 1.5, seg, dtype=np.float32)  # the fake models depend on the place in the window
    runs = [lambda c, k=k: np.stack([np.tanh(c * ramp * k), c * ramp + k]) for k in (1, 2, 3)]

    def read(start, m):
        out = np.zeros((2, m), np.float32)
        a, b = max(0, start), min(n, start + m)
        if b > a:
            out[:, a - start : b - start] = x[:, a:b]
        return out

    weight = np.minimum(np.arange(1, seg + 1), np.arange(seg, 0, -1)).astype(np.float32) / (seg // 2)
    expected = np.zeros((2, 2, n), np.float32)
    for run, w, shift in zip(runs, weights, shifts, strict=True):
        skip = separate.MAX_SHIFT - shift
        total = n + skip
        acc, acc_w = np.zeros((2, 2, total + seg), np.float32), np.zeros(total + seg, np.float32)
        for off in range(0, total, stride):
            size = min(seg, total - off)
            left = (seg - size) // 2
            acc[..., off : off + size] += weight[:size] * run(read(off - left - skip, seg))[..., left : left + size]
            acc_w[off : off + size] += weight[:size]
        expected += (acc[..., :total] / acc_w[:total])[..., skip:] * np.float32(w)[:, None, None]
    expected /= np.float32([3, 2])[:, None, None]

    pieces = list(separate.stream_bag(runs, weights, read, n, seg, shifts))
    assert max(p.shape[-1] for p in pieces) <= stride
    np.testing.assert_allclose(np.concatenate(pieces, -1), expected, atol=1e-6)


def test_separate_pads_the_normalized_track_with_zeros(separate, tmp_path):
    import numpy as np

    x = np.random.default_rng(1).normal(0.3, 2, size=(1000, 2)).astype(np.float32)
    (tmp_path / "mix").write_bytes(x.tobytes())
    track = separate.RawTrack(tmp_path / "mix")
    track.mean, track.std = separate.level(track)
    mono = x.mean(1)
    assert track.n == 1000
    assert np.isclose(track.mean, mono.mean(), atol=1e-6) and np.isclose(track.std, mono.std(ddof=1), atol=1e-6)
    got = track.read(-10, 1020)
    assert not got[:, :10].any() and not got[:, 1010:].any()  # silence outside, not (0 - mean) / std
    np.testing.assert_allclose(got[:, 10:1010], (x.T - track.mean) / track.std, atol=1e-6)


# --- the mix and the voice (gpu/scripts/dub_gaps.py, dub_text.py) -----------------------------------------------


def _gpu_script(name, monkeypatch):
    import importlib

    pytest.importorskip("numpy")
    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module(name)


def test_mute_covers_the_word_tail_and_short_gaps_but_leaves_laughter(monkeypatch):
    gaps = _gpu_script("dub_gaps", monkeypatch)
    import numpy as np

    sr = 1000
    voice = np.zeros(10 * sr, np.float32)
    voice[1000:2300] = 0.1  # the word is timed 1.0-2.0, the voice goes on to 2.3
    voice[2700:3000] = 0.1
    voice[4500:6500] = 0.1  # laughter, no words
    spans = gaps.mute_spans([(1.0, 2.0), (2.7, 3.0), (8.0, 8.5)], voice, sr)
    assert len(spans) == 2  # the 0.3 s between the first two words stays muted
    assert spans[0][0] <= 0.9 and 3.1 <= spans[0][1] < 4.0
    assert spans[1][0] >= 7.8  # nothing between 4.0 and 7.8 is muted: the laughter stays


def test_mute_never_grows_into_a_line_that_keeps_its_original_sound(monkeypatch):
    gaps = _gpu_script("dub_gaps", monkeypatch)
    import numpy as np

    spans = gaps.mute_spans([(1.0, 2.0), (2.7, 3.5)], np.full(5000, 0.1, np.float32), 1000, stay=[(2.25, 2.45)])
    assert len(spans) == 2
    assert spans[0][1] <= 2.2 and spans[1][0] >= 2.5


def test_a_name_in_the_other_alphabet_is_not_a_translation(monkeypatch):
    text = _gpu_script("dub_text", monkeypatch)
    assert text.same_name("Sinimedia.", "Синимедиа.")
    assert not text.same_name("Stop!", "Стоп!")  # too short to tell a name from a word
    assert not text.same_name("Hayot chiroyli", "Жизнь прекрасна")
    assert not text.same_name("Sinimedia.", "电影媒体")


def test_the_pitch_tells_the_gender_only_when_the_cast_does_not(monkeypatch):
    text = _gpu_script("dub_text", monkeypatch)
    her = {"gender_guess": "female", "median_f0_hz": 197.2, "speech_s": 66.9}
    assert text.heard_gender("Narrator (voice-over), unnamed reflective speaker", her) == "woman"
    assert text.heard_gender("Captain Owen, a man", her) is None  # a shouting man measures high: the cast is right
    assert text.heard_gender("Fan", {**her, "speech_s": 1.2}) is None
    assert text.heard_gender("Fan", {"gender_guess": None, "median_f0_hz": None, "speech_s": 9}) is None
    assert text.heard_gender("Fan", None) is None


def test_a_word_written_long_goes_to_the_voice_as_the_word(monkeypatch):
    """2026-12-29: the voice model read such a word letter by letter, and all nine takes were heard as two words."""
    text = _gpu_script("dub_text", monkeypatch)
    assert text.unstretched("Нееееет!!") == "Нет!!"
    assert text.unstretched("Не-е-ет! Сто-о-ой! Не-ет!") == "Нет! Стой! Нет!"  # noqa: RUF001
    assert text.unstretched("НЕЕЕТ, пожааалуйста") == "НЕТ, пожалуйста"  # noqa: RUF001
    assert text.unstretched("Nooo! Yoʻoooq! Hayııır!") == "No! Yoʻq! Hayır!"  # noqa: RUF001
    # two in a row are words, a hyphen joins words, and numbers, numerals and a name of one letter are what they are
    same = (
        "Длиннее сообщение, пресс-секретарь и мини-игра: 1000 рублей, Генрих VIII, "
        "ООО «Ааа». А-а-а! Я-я не знаю."  # noqa: RUF001
    )
    assert text.unstretched(same) == same
    assert text.unstretched("Schifffahrt, Seeelefant", "de") == "Schifffahrt, Seelefant"
    # ... and where it was long is kept, for the take: its only vowel, its last one, or one inside it (not found there)
    assert text.long_vowels("Нееееет!!") == [(0, 1, "only", 4)]
    assert text.long_vowels("Мамааа, нееет!") == [(0, 2, "last", 2), (1, 2, "only", 2)]
    assert text.long_vowels("Ну пожааалуйста, отпуститеее!") == [(1, 3, "inside", 2), (2, 3, "last", 2)]  # noqa: RUF001
    assert text.long_vowels("Не-ет! Yoʻoooq!") == [(0, 2, "only", 1), (1, 2, "only", 3)]  # noqa: RUF001
    assert text.long_vowels(same) == []


# --- songs keep their sound, voices do not squeak (2026-12-23) ---------------------------------------------------


def test_a_phrase_is_sung_when_most_answers_say_so(line_cast):
    assert line_cast.sung([[1, 2, 3], [2, 3], [3, 9]]) == [2, 3]
    assert line_cast.sung([[1, 2], [2]]) == [2]  # a failed third request: both must agree
    assert line_cast.sung([[], [], []]) == []


def test_songs_are_asked_three_times_and_one_answer_alone_is_not_enough(line_cast):
    def ask(answers):
        def one(system, user, good, what, max_tokens):
            a = answers[int(what.split("/")[1])]
            return None if a is None else good({"songs": a})

        return one

    def find(answers, saved=None):
        saved = {} if saved is None else saved
        return line_cast.find_songs(ask(answers), "", "", "", 10, saved, lambda: None)

    assert find(["2-4 99", "3-4", "4"]) == [3, 4]  # 99 is not a phrase
    assert find(["2-4", None, None]) == []
    assert find(["", "", ""]) == []
    assert find([None, "5", "5"], {"songs": {"0": [5, 6]}}) == [5]  # resumed: the saved answer counts


def test_a_scrap_between_two_verses_is_part_of_the_song(line_cast):
    ph = line_cast.phrases(
        _words(("A", 0, "la la la la."), ("A", 10, "short scrap."), ("A", 20, "this one is long speech."))
        + _words(("B", 30, "hey you."), ("A", 40, "la la la la."), ("A", 60, "thank you."))
    )
    who = {i: u[0]["speaker"] for i, u in enumerate(ph, 1)}
    assert line_cast.between_verses([1, 5], ph, who) == {1, 2, 5}


def test_a_word_stretched_over_silence_is_cut(monkeypatch):
    gaps = _gpu_script("dub_gaps", monkeypatch)
    assert gaps.plausible_end({"word": "orningdan...", "start": 110.7, "end": 126.5}) < 114
    assert gaps.plausible_end({"word": "yoq", "start": 1.0, "end": 1.2}) == 1.2


def test_a_take_far_above_the_original_pitch_squeaks(monkeypatch):
    pytest.importorskip("librosa")
    pitch = _gpu_script("dub_pitch", monkeypatch)
    import numpy as np

    t = np.arange(24000) / 24000
    voice = sum(np.sin(2 * np.pi * 230 * k * t) / k for k in range(1, 6)).astype(np.float32)
    assert abs(pitch.voice_pitch(voice, 24000) - 230) < 5
    assert pitch.voice_pitch(np.zeros(24000, np.float32), 24000) is None
    # the pitch a take should have: the line's own, within what a synthetic voice can carry
    assert pitch.wanted(240, 230, "woman") == 240
    assert pitch.wanted(590, 398, "woman") == pytest.approx(1.35 * 250)  # she only cries: not above a speaking voice
    assert pitch.wanted(229, 125, "man") == pytest.approx(1.35 * 125)  # another voice measured over his
    assert pitch.wanted(80, 125, "man") == pytest.approx(0.75 * 125)
    assert pitch.wanted(231, 398, "woman") == 231  # her one calm line stays calm
    # a take that starts at one pitch and ends at another, where the original does not
    assert pitch.jump((264, 171), (240, 232)) > 0.1
    assert pitch.jump((180, 250), (175, 255)) == 0  # the original question rises the same way
    assert pitch.jump((180, 250), (255, 175)) > 0  # ... not when it falls there
    assert pitch.jump((272, 278), (177, 295)) == 0  # a steady take is fine whatever the original does
    assert pitch.jump((230, 215)) == 0 and pitch.jump(None) == 0
    assert pitch.wanted(None, 230, "woman") == 230 and pitch.wanted(300, None) == 300
    assert pitch.wanted(500, 400) == 500  # a child: no speaking pitch assumed


def test_a_take_is_moved_to_the_pitch_and_keeps_its_length(monkeypatch):
    pytest.importorskip("parselmouth")
    np = pytest.importorskip("numpy")
    pitch = _gpu_script("dub_pitch", monkeypatch)
    t = np.arange(24000) / 24000
    y = sum(np.sin(2 * np.pi * 185 * k * t) / k for k in range(1, 9)).astype(np.float32) * 0.1
    moved = pitch.repitch(y, 24000, 240 / 185)
    assert len(moved) == len(y)
    assert pitch.voice_pitch(moved, 24000) == pytest.approx(240, rel=0.03)


def test_the_vowel_of_a_word_written_long_is_held(monkeypatch):
    """2026-12-29, «Нееееет!!»: the model says the word in the time a word takes, whatever time it is given - the
    length is given to the take: its vowel is found and lengthened, the pitch and the sounds around it as they were."""
    pytest.importorskip("parselmouth")
    import numpy as np

    pitch = _gpu_script("dub_pitch", monkeypatch)
    sr = 24000
    t = np.arange(sr) / sr
    tone = sum(np.sin(2 * np.pi * 230 * k * t) / k for k in range(1, 9)).astype(np.float32) * 0.1
    quiet = sum(np.sin(2 * np.pi * 230 * k * t) / k for k in range(1, 3)).astype(np.float32) * 0.02
    rng = np.random.default_rng(1)
    hiss = (rng.standard_normal(sr) * 0.02).astype(np.float32)
    # 0.2 s of silence, a consonant, "ма-ма" (the second vowel 0.2 s long), a hiss, silence
    y = np.concatenate([np.zeros(4800, np.float32), hiss[:1200], tone[:3600], quiet[:1200], tone[:4800], hiss[:2400]])
    y = np.concatenate([y, np.zeros(4800, np.float32)])
    runs = pitch.loud_voice(y, sr)
    assert len(runs) == 2
    assert runs[0][0] == pytest.approx(0.25, abs=0.03) and runs[1][1] == pytest.approx(0.65, abs=0.03)
    one = pitch.vowel(y, sr)  # a word of one vowel: its longest stretch of voice
    assert one == runs[1] and pitch.vowel(y, sr, 0.0, 0.42) == runs[0]  # ... of the word that is there
    assert pitch.vowel(np.zeros(sr, np.float32), sr) is None and pitch.vowel(y, sr, a=0.75) is None
    longer, added = pitch.held(y, sr, [(one, 0.4)])
    assert added == pytest.approx(0.4, abs=0.01) and len(longer) == len(y) + round(added * sr)
    assert pitch.voice_pitch(longer, sr) == pytest.approx(230, rel=0.03)
    # only the vowel is another sound: what is before it and after it is the take, sample for sample
    assert np.array_equal(longer[:9600], y[:9600]) and np.array_equal(longer[-7000:], y[-7000:])
    middle = longer[int(0.5 * sr) : int(0.95 * sr)]  # the held vowel: as loud all along, no hole where it was joined
    level = np.array([np.sqrt(np.mean(middle[i : i + 480] ** 2)) for i in range(0, len(middle) - 480, 240)])
    assert level.min() > 0.7 * level.max()
    most, added = pitch.held(y, sr, [(one, 9.0)])  # never more than so many times its length
    assert added < pitch.HOLD_MOST * (one[1] - one[0]) and len(most) < len(y) + sr
    same, added = pitch.held(y, sr, [(one, 0.0)])
    assert added == 0 and np.array_equal(same, y)


def test_a_voice_on_the_phone_is_told_by_its_missing_lows(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pitch = _gpu_script("dub_pitch", monkeypatch)
    sr = 16000
    t = np.arange(2 * sr) / sr
    full = sum(np.sin(2 * np.pi * 240 * k * t) / k for k in range(1, 20)).astype(np.float32) * 0.1
    cut = pitch.on_phone(full, sr)
    assert pitch.lows_db(full, sr) > -5 and pitch.lows_db(cut, sr) < -20
    assert pitch.lows_db(full[:1000], sr) is None
    rows = [
        ("L1", "laylo", 10.0, -3.0, 250),  # at home
        ("L2", "laylo", 100.0, -34.0, 250),  # on the phone
        ("L3", "laylo", 104.0, None, None),  # "Alo." between two phone lines: on the phone too
        ("L4", "laylo", 108.0, -30.0, 240),
        ("L5", "laylo", 300.0, -40.0, 450),  # a cry: nothing under 400 Hz at this pitch, nothing near it to go by
        ("L6", "aziz", 106.0, -2.0, 120),  # the near side of the call
        ("L7", "laylo", 112.0, -45.0, 500),  # a cry during the call, a full line after it: not told
        ("L8", "laylo", 120.0, -1.0, 250),
    ]
    assert pitch.thin_lines(rows) == {"L2", "L3", "L4"}


def test_a_take_that_begins_high_is_brought_to_its_own_level(monkeypatch):
    pytest.importorskip("parselmouth")
    np = pytest.importorskip("numpy")
    pitch = _gpu_script("dub_pitch", monkeypatch)
    sr = 24000

    def tone(hz, seconds):
        t = np.arange(int(seconds * sr)) / sr
        return sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 9))

    y = (np.concatenate([tone(430, 0.5), tone(260, 1.5)]) * 0.1).astype(np.float32)  # "thin at first, then clear"
    assert pitch.quarters(y, sr)[0] == pytest.approx(430, rel=0.03)
    held = pitch.repitch(y, sr, 1.0, lo=208, hi=325)
    q = pitch.quarters(held, sr)
    assert len(held) == len(y)
    assert q[0] < 345 and q[2] == pytest.approx(260, rel=0.03) and q[3] == pytest.approx(260, rel=0.03)
    assert pitch.quarters(y[:sr], sr) == []  # too short to be told by quarters


# --- a voice-over reader: one woman says the translation for everybody (2026-12-24) ------------------------------


def _reader_film():
    """Aziz speaks low himself and high through the reader; a doorman and an employer woman only through her."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    reader, aziz, heroine = (rng.normal(size=32) for _ in range(3))

    def near(v):
        v = v + 0.25 * rng.normal(size=32)
        return list(v / np.linalg.norm(v))

    cast = [
        {"id": i, "name": i, "role": r, "gender": g}
        for i, r, g in (
            ("A", "businessman", "man"),
            ("H", "worker", "woman"),
            ("D", "gray-bearded doorman", "man"),
            ("R", "employer", "woman"),
        )
    ]
    rows = [("A", 120, aziz)] * 6 + [("H", 240, heroine)] * 6 + [("A", 250, reader)] * 4 + [("D", 245, reader)] * 2
    rows += [("R", 260, reader)] * 5 + [("H", 255, reader)] * 2 + [("D", 240, None)]
    who = {i: c for i, (c, _, _) in enumerate(rows, 1)}
    pitch = [hz for _, hz, _ in rows]
    prints = {i: near(v) for i, (_, _, v) in enumerate(rows, 1) if v is not None}
    return cast, who, pitch, prints


def test_the_reader_is_found_by_the_men_she_speaks_for(line_cast):
    cast, who, pitch, prints = _reader_film()
    read = line_cast.read_over(who, cast, pitch, prints)
    # Aziz's high phrases, the doorman's, the employer's, the heroine's two; the last has no fingerprint: as before it
    assert read == set(range(13, 27))
    assert line_cast.read_only(who, read, cast, pitch, set(prints)) == ["R", "D"]  # no voice of their own
    assert line_cast.read_over(who, cast, pitch, prints, skip=set(range(13, 19))) == set()  # too few men's phrases
    # one man alone with a high voice and no low phrases is not a reader: he is asked about as before
    solo = {i: c for i, c in who.items() if c in ("D", "H")}
    assert line_cast.read_over(solo, cast, pitch, prints) == set()
    assert line_cast.read_over(who, cast, pitch, {}) == set()
    # two men who both have low phrases and shout in voices that sound alike: nobody reads for them
    heroes = [dict(c, id=i) for c, i in zip(cast[:1] * 2, "AB", strict=True)]
    shouts = {i: ("A" if i % 2 else "B") for i in range(1, 25)}
    hz = [120 if i <= 12 else 260 for i in range(1, 25)]
    same = {i: prints[13 + i % 4] for i in range(13, 25)} | {i: prints[1 + i % 4] for i in range(1, 13)}
    assert line_cast.read_over(shouts, heroes, hz, same) == set()
    # bit parts who only shout: far above a speaking voice, no reader
    loud = [350 if 13 <= i <= 18 else hz for i, hz in enumerate(pitch, 1)]
    assert line_cast.read_over(who, cast, loud, prints) == set()
    # the high phrases are in the man's own voice (he shouts): no reader either
    own = {**prints, **dict.fromkeys(range(1, 7), prints[13])}
    assert line_cast.read_over(who, cast, pitch, own) == set()
    # boys are voiced by women everywhere: they are not the men a reader is found by
    boys = [dict(c, gender="boy") if c["id"] in "AD" else c for c in cast]
    assert line_cast.read_over(who, boys, pitch, prints) == set()


def test_a_phrase_on_the_wrong_side_of_a_phone_call_changes_hands(line_cast):
    # a father (full voice, 130 Hz) is phoned by a psychologist (thin voice, 225 Hz)
    rows = [
        ("P", 0.0, 245, -25.0),
        ("F", 4.0, 136, 3.0),
        ("P", 6.0, 230, -20.0),
        ("P", 10.0, 124, 11.0),  # "Is everything all right?" - a full low voice: the father's
        ("P", 10.6, None, 6.0),  # "What is it?" - no pitch, right after it: his too
        ("P", 13.0, 220, -21.0),
        ("P", 17.0, 220, -27.0),
        ("F", 20.0, 133, 5.0),
        ("F", 22.0, 263, -21.0),  # "All right," - thin: hers
        ("P", 23.0, None, -37.0),
        ("F", 24.0, 93, 4.0),
        ("F", 26.0, 130, 2.0),
        ("P", 28.0, 240, -13.0),  # between thin and full: it does not show its side
        ("F", 30.0, None, 9.0),  # full, no pitch, nobody of the other side next to it: stays
    ]
    who = {i: c for i, (c, _, _, _) in enumerate(rows, 1)}
    ph = [[{"start": t, "end": t + 0.5}] for _, t, _, _ in rows]
    moved = line_cast.phone_sides(who, ph, [hz for _, _, hz, _ in rows], [db for _, _, _, db in rows])
    assert moved == {4: "F", 5: "F", 9: "P"}
    # the same voices without a call (too few phrases around to show a side): nothing moves
    few = {i: c for i, c in who.items() if i in (1, 2, 4)}
    assert line_cast.phone_sides(few, ph, [hz for _, _, hz, _ in rows], [db for _, _, _, db in rows]) == {}


def test_a_stretched_last_word_does_not_stretch_its_phrase(line_cast):
    u = [{"word": "sorab", "start": 329.6, "end": 329.9}, {"word": "ol..", "start": 330.0, "end": 336.2}]
    assert line_cast.spoken_end(u) == pytest.approx(331.5)  # 1.5 s for a short word at most
    assert line_cast.spoken_end(u[:1]) == pytest.approx(329.9)


def test_a_word_before_a_comma_goes_with_its_sentence(line_cast):
    def phrase(start, group, *words):
        return [
            {"word": w, "start": start + 0.3 * k, "end": start + 0.3 * k + 0.25, "speaker": group}
            for k, w in enumerate(words)
        ]

    ph = [
        phrase(0.0, "g1", "Bor,"),
        phrase(0.6, "g1", "sorab", "ol."),
        phrase(5.0, "g1", "kill", "her,"),
        phrase(5.8, "g1", "Mom."),
        phrase(9.0, "g2", "Aziz,"),
        phrase(9.5, "g2", "nima", "deding?"),
        phrase(12.0, "g1", "Xop,"),
        phrase(12.5, "g3", "sog", "boling."),
    ]
    who = {1: "H", 2: "A", 3: "A", 4: "H", 5: "H", 6: "A", 7: "H", 8: "A"}
    assert line_cast.comma_heads(who, ph, [None] * 8) == {1: "A", 5: "A"}  # 7: another voice group answers
    assert line_cast.comma_heads(who, ph, [None, 120, 120, 250, 250, 120, None, None]) == {1: "A"}  # another pitch


def test_the_woman_of_the_conversation_and_an_age_for_a_made_voice(line_cast):
    cast, who, _pitch, _prints = _reader_film()
    ph = [[{"start": 10.0 * i, "end": 10.0 * i + 2}] for i in range(len(who))]
    read = set(range(13, 26))
    assert line_cast.women_there("D", who, ph, read, cast) == ["R", "H"]
    far = [[{"start": 1000.0 * i, "end": 1000.0 * i + 2}] for i in range(len(who))]
    assert line_cast.women_there("D", who, far, read, cast) == []
    # a bit part that was only a listener's face: the two women take turns
    talk = {1: "H", 2: "X", 3: "R", 4: "H", 5: "X", 6: "H", 7: "X", 8: "X", 9: "R", 10: "X", 11: "R"}
    at = [[{"start": 3.0 * i, "end": 3.0 * i + 2}] for i in range(len(talk))]
    assert line_cast.turn(2, talk, at, ["R", "H"]) == "R"  # between the two of them: the one named first
    assert line_cast.turn(5, talk, at, ["R", "H"]) == "R"  # between two phrases of H: the other woman
    assert line_cast.turn(10, talk, at, ["R", "H"]) == "H"  # between two phrases of R
    assert line_cast.turn(7, talk, at, ["R", "H"]) == "R"  # next to its own phrase: nothing to go by
    assert line_cast.turn(5, talk, at, ["H"]) == "H"  # one woman there
    assert line_cast.age_of(cast[2]) == "elderly" and line_cast.age_of(cast[0]) == "middle-aged"
    assert line_cast.age_of({"name": "Shop girl", "role": "a bit part"}) == "young adult"


# --- a man the original voices with a woman (2026-12-23) ---------------------------------------------------------


def test_only_men_who_never_sound_low_are_asked_about(line_cast):
    cast = [{"id": i, "name": i, "gender": g} for i, g in (("A", "man"), ("B", "man"), ("C", "woman"), ("D", "man"))]
    cast.append({"id": "XM@SPK_01", "name": "Another man", "gender": "man"})
    who, pitch = {}, []
    for c, hz in (
        ("A", (233, 220, 243, 239, 225)),  # a woman's voice in every phrase
        ("B", (320, 300, 119, 260, 123)),  # shouts a lot, but a man
        ("C", (233, 220, 243, 239, 225)),
        ("D", (300, None, 280, 290)),  # too few phrases to tell
        ("XM@SPK_01", (300, 280, 290, 310)),  # not one person
    ):
        for h in hz:
            pitch.append(h)
            who[len(pitch)] = c
    assert line_cast.high_men(who, cast, pitch) == ["A"]
    assert line_cast.high_men(who, cast, pitch, skip={1, 2}) == []  # sung phrases do not count


def test_a_bit_part_seen_as_another_man_of_the_cast_is_a_listener(line_cast):
    names = ["Aziz aka", "Doorman"]
    seen = [{"seen": "Aziz aka"}, {"seen": "aziz aka"}, {"seen": ""}]
    assert line_cast.listener(seen, names) == "Aziz aka"
    assert line_cast.listener(seen[1:], names) is None  # one answer of two
    assert line_cast.listener([{"seen": "Somebody else"}] * 3, names) is None  # not a man of the cast
    assert line_cast.listener([{"speaker": "man"}] * 3, names) is None  # answers of a run without frames
    assert line_cast.listener([], names) is None


def test_only_a_man_the_reader_speaks_for_gets_a_made_voice(line_cast):
    brother = {"id": "B", "name": "Jin Hu", "role": "the hunter's younger brother", "gender": "man"}
    said = {"speaker": "man", "name": "Jin Hu", "role": "", "age": "young adult"}
    assert line_cast.man_voice(said, brother, reader=False) is None  # an anime youth keeps his high voice
    assert line_cast.man_voice(said, brother, reader=True) == "young adult"
    doorman = {"id": "D", "name": "Doorman", "role": "gray-bearded doorman", "gender": "man"}
    assert line_cast.man_voice(None, doorman, reader=True) == "elderly"  # no clear answer: by the cast's words
    assert line_cast.man_voice({"speaker": "man", "age": "?"}, doorman, reader=True) == "elderly"


def test_the_voice_is_settled_only_by_a_majority(line_cast):
    a = [{"speaker": s, "name": n} for s, n in (("man", "1"), ("woman", "2"), ("man", "3"))]
    assert line_cast.whose_voice(a)["name"] == "1"
    assert line_cast.whose_voice(a[:2]) is None
    assert line_cast.whose_voice(a[:1]) is None  # one answer alone changes nothing
    assert line_cast.whose_voice([{"speaker": "unsure"}] * 3) is None
    assert line_cast.whose_voice([]) is None


def test_the_question_about_a_voice_survives_bad_answers_and_a_resume(line_cast):
    man = {"id": "A", "name": "Captor", "role": "threatens her"}
    good = {"speaker": "Man", "name": "Captor", "age": "middle-aged"}

    def ask(answers, saved):
        asked = []

        def request(messages, what, max_tokens, ok):
            asked.append(what)
            return ok(answers[int(what[-1])])

        return line_cast.ask_voice(request, "", man, ["1: Get up."], [], saved, lambda: None), sorted(asked)

    assert ask([good, None, {"speaker": "maybe"}], {}) == (None, ["voice A/0", "voice A/1", "voice A/2"])
    saved = {"A/0": {"speaker": "man", "name": "x", "role": "", "age": ""}}
    got, asked = ask([None, good, good], saved)
    assert got["speaker"] == "man" and asked == ["voice A/1", "voice A/2"]
