"""The editor of a finished dub: what a person changes is laid over the pipeline's lines (gpu/scripts/dub_edits.py),
the API keeps it and queues requests for the GPU host, and the host runs them one after another (dubbing/editing.py).
Also the two rules of 2026-12-26 for a voice that does not change from line to line: one colour (dub_tone.py) and a
pitch that is nudged, not pulled (dub_pitch.aimed / step_to)."""

import importlib
import json
from pathlib import Path
from unittest import mock

from django.core.files.storage import default_storage
from django.test import override_settings

import pytest
from rest_framework.test import APIClient

from dubbing import editing
from dubbing.models import Editor, Job, JobOutput
from dubbing.serializers import clean_edits


def gpu_script(name, monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module(name)


@pytest.fixture
def api(user):
    c = APIClient()
    c.force_authenticate(user)
    return c


@pytest.fixture
def done_job(user):
    return Job.objects.create(
        owner=user, src_lang="uz", target_langs=["ru", "tr"], source_url="https://example.com/v", state=Job.State.DONE
    )


@pytest.fixture
def sent():
    """Requests that would go to the GPU host's queue."""
    with mock.patch("dubbing.editing.send") as send:
        yield send


def url(job, lang="ru", verb=""):
    return f"/api/v1/dubbing/jobs/{job.uid}/editor/{lang}/{verb + '/' if verb else ''}"


# --- the edits over the lines -------------------------------------------------------------------------------------


LINES = [
    {"id": "L001", "speaker": "CHR_01", "start": 1.0, "end": 3.0, "dur": 2.0, "text_src": "salom"},
    {"id": "L002", "speaker": "CHR_02", "start": 3.4, "end": 5.0, "dur": 1.6, "text_src": "xayr", "song": True},
    {"id": "L003", "speaker": "CHR_01", "start": 6.0, "end": 6.15, "dur": 0.15, "text_src": "ha"},
]


def test_lines_without_edits_stay_as_the_pipeline_made_them(monkeypatch):
    edits = gpu_script("dub_edits", monkeypatch)
    lines, words = edits.apply(LINES, {"L001": "привет"}, edits.load(""))
    assert [(x["at"], x["until"], x["mode"], x["force"]) for x in lines] == [
        (1.0, 3.0, None, False),
        (3.4, 5.0, None, False),
        (6.0, 6.15, None, False),  # a line of 0.15 s keeps its own end: nothing is rounded up
    ]
    assert words == {"L001": "привет"} and LINES[0].get("at") is None  # the manifest's lines are not touched


def test_edits_change_words_speaker_place_and_mode(monkeypatch, tmp_path):
    edits = gpu_script("dub_edits", monkeypatch)
    f = tmp_path / "edits_ru.json"
    f.write_text(
        json.dumps(
            {
                "lines": {
                    "L001": {"text": " здравствуй ", "speaker": "CHR_02", "at": 1.5, "gain": 3, "pitch": 0.94},
                    "L002": {"mode": "dub", "text": "пока"},
                    "L003": {"mode": "mute"},
                },
                "added": {
                    "N001": {"start": 8.0, "end": 9.5, "speaker": "NEW_1", "text": "ещё"},
                    "N002": {"start": 9.0, "end": 9.1, "text": "мало"},  # too short to be a line
                    "N003": {"start": 10.0, "end": 12.0, "text": " "},  # no words
                },
                "characters": {"CHR_02": {"sample": {"line": "L003"}}},
                "roles": {"NEW_1": "Guard, a man"},
            }
        )
    )
    e = edits.load(f)
    lines, words = edits.apply(LINES, {"L001": "привет"}, e)
    by = {x["id"]: x for x in lines}
    assert list(by) == ["L001", "L002", "L003", "N001"]
    assert (by["L001"]["speaker"], by["L001"]["at"], by["L001"]["until"]) == ("CHR_02", 1.5, 3.5)  # moved, as long
    assert (by["L001"]["start"], by["L001"]["end"]) == (1.0, 3.0)  # where its original words are: unchanged
    assert words["L001"] == "здравствуй" and words["L002"] == "пока" and words["N001"] == "ещё"
    assert by["L002"]["force"] and by["L002"]["mode"] is None  # a song the person wants dubbed
    assert by["L003"]["mode"] == "mute"
    assert by["N001"]["added"] and by["N001"]["dur"] == 1.5 and by["N001"]["force"]
    assert edits.roles({"CHR_01": "Aziz, a man"}, e) == {"CHR_01": "Aziz, a man", "NEW_1": "Guard, a man"}
    assert edits.picked(by["L001"], e) == {"line": "L003"}  # his character's sample (the speaker is CHR_02 now)
    assert edits.picked(by["L003"], e) is None
    assert edits.tuning(by["L001"], e) == (3.0, 0.94) and edits.tuning(by["L003"], e) == (0.0, 1.0)
    was = edits.recipe(by["L001"], words["L001"], edits.picked(by["L001"], e), 0.94)
    assert was == {"text": "здравствуй", "speaker": "CHR_02", "sample": {"line": "L003"}, "pitch": 0.94}


def test_an_added_line_can_be_left_as_the_original_sound(monkeypatch):
    """2026-12-29, a scream the voice model cannot give: the page played the original for such a line, the mix went on
    dubbing it - an added line was always a dubbed one."""
    edits = gpu_script("dub_edits", monkeypatch)
    e = edits.load("")
    e["added"] = {
        "N001": {"start": 8.0, "end": 9.0, "speaker": "CHR_01", "text": "Нееет!", "mode": "original"},
        "N002": {"start": 10.0, "end": 11.0, "speaker": "CHR_01", "mode": "original"},  # no words: only the sound
        "N003": {"start": 12.0, "end": 13.0, "speaker": "CHR_01", "text": "да"},
        "N004": {"start": 14.0, "end": 15.0, "speaker": "CHR_01", "text": "нет", "mode": "mute"},  # taken away
    }
    lines, words = edits.apply(LINES, {}, e)
    by = {x["id"]: x for x in lines}
    assert [i for i in by if i.startswith("N")] == ["N001", "N002", "N003"]
    assert (by["N001"]["mode"], by["N001"]["force"]) == ("original", False)  # not voiced, its stretch is not muted
    assert (by["N002"]["mode"], by["N002"]["force"]) == ("original", False) and "N002" not in words
    assert (by["N003"]["mode"], by["N003"]["force"]) == (None, True)
    assert words == {"N001": "Нееет!", "N003": "да"}  # the words stay: the subtitles show them


def test_only_what_the_scripts_understand_is_kept():
    got = clean_edits(
        {
            "lines": {
                "L001": {
                    "text": "да",
                    "speaker": "CHR_02",
                    "mode": "mute",
                    "gain": 30,
                    "pitch": 1.1,
                    "at": "2.5",
                    "x": 1,
                },
                "L002": {"sample": {"start": 10, "end": 10.2}, "gain": 0, "pitch": 1},  # nothing valid left
                "L003": {"sample": {"start": 10, "end": 14.123, "text": "words"}},
                "../etc": {"text": "no"},
            },
            "added": {
                "N001": {"start": 1, "end": 3, "text": "новая", "speaker": "NEW_1"},
                "N002": {"start": 1, "end": 3},
            },
            "characters": {"CHR_01": {"sample": {"line": "L009"}}, "CHR_02": {"sample": {"line": "nope"}}},
            "roles": {"NEW_1": " Guard, a man ", "bad label!": "x"},
            "junk": 1,
        }
    )
    assert got == {
        "lines": {
            "L001": {"text": "да", "speaker": "CHR_02", "mode": "mute", "at": 2.5, "pitch": 1.1},
            "L003": {"sample": {"start": 10.0, "end": 14.12, "text": "words"}},
        },
        "added": {"N001": {"text": "новая", "speaker": "NEW_1", "start": 1.0, "end": 3.0}},
        "characters": {"CHR_01": {"sample": {"line": "L009"}}},
        "roles": {"NEW_1": "Guard, a man"},
    }


# --- the API ------------------------------------------------------------------------------------------------------


def test_opening_the_editor_prepares_it_once(api, done_job, sent, django_capture_on_commit_callbacks):
    with django_capture_on_commit_callbacks(execute=True):
        r = api.post(url(done_job, verb="open"))
    assert r.status_code == 200 and r.data["state"] == "preparing" and r.data["lang"] == "ru"
    assert [q["action"] for q in r.data["queue"]] == ["prepare"] and sent.call_count == 1
    with django_capture_on_commit_callbacks(execute=True):
        again = api.post(url(done_job, verb="open"))
    assert len(again.data["queue"]) == 1 and sent.call_count == 1  # a second window does not prepare it twice
    assert api.get(url(done_job)).data["job"] == str(done_job.uid)
    assert r.data["files"].endswith(f"dubbing/{done_job.uid}/editor/") and r.data["state_url"] is None  # not ready yet
    assert api.get(url(done_job, lang="tr")).status_code == 404  # that language was never opened
    assert api.post(url(done_job, lang="en", verb="open")).status_code == 404  # not a language of the job


def test_the_editor_is_for_finished_jobs_of_the_user(api, user, superuser, done_job):
    running = Job.objects.create(owner=user, src_lang="uz", target_langs=["ru"], state=Job.State.RUNNING)
    assert api.post(url(running, verb="open")).status_code == 400
    theirs = Job.objects.create(owner=superuser, src_lang="uz", target_langs=["ru"], state=Job.State.DONE)
    assert api.post(url(theirs, verb="open")).status_code == 404
    assert APIClient().get(url(done_job)).status_code in (401, 403)


def test_changes_are_saved_and_a_stale_page_is_told(api, done_job):
    e = Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)
    r = api.patch(url(done_job), {"edits": {"lines": {"L001": {"text": "да"}}}, "revision": 0}, format="json")
    assert r.status_code == 200 and r.data["revision"] == 1 and r.data["dirty"]
    assert r.data["edits"]["lines"] == {"L001": {"text": "да"}}
    late = api.patch(url(done_job), {"edits": {"lines": {}}, "revision": 0}, format="json")  # another window, older
    assert late.status_code == 409 and late.data["revision"] == 1
    e.refresh_from_db()
    assert e.edits["lines"] == {"L001": {"text": "да"}}
    assert api.patch(url(done_job), {"edits": "nonsense", "revision": 1}, format="json").status_code == 400


def test_requests_are_checked_and_queued_in_order(api, done_job, sent, django_capture_on_commit_callbacks):
    e = Editor.objects.create(job=done_job, lang="ru")
    assert api.post(url(done_job, verb="voice"), {"lines": ["L001"]}, format="json").status_code == 400  # not ready
    Editor.objects.filter(pk=e.pk).update(state=Editor.State.READY)
    for body in ({}, {"lines": []}, {"lines": ["../x"]}, {"lines": "L001"}):
        assert api.post(url(done_job, verb="voice"), body, format="json").status_code == 400
    assert api.post(url(done_job, verb="take"), {"line": "L001", "n": "2"}, format="json").status_code == 400
    with django_capture_on_commit_callbacks(execute=True):
        api.post(url(done_job, verb="voice"), {"lines": ["L002", "L001", "L002"]}, format="json")
        api.post(url(done_job, verb="take"), {"line": "L001", "n": 2}, format="json")
        api.post(url(done_job, verb="build"))
        r = api.post(url(done_job, verb="build"))  # one build waiting is enough
    assert [(q["action"], q.get("lines"), q.get("n")) for q in r.data["queue"]] == [
        ("voice", ["L002", "L001"], None),
        ("take", None, 2),
        ("build", None, None),
    ]
    assert sent.call_count == 3


def test_the_editor_page_needs_the_jobs_owner(client, user, superuser, done_job):
    path = f"/en/studio/{done_job.uid}/editor/ru/"
    assert client.get(path).status_code == 302  # to the login
    client.force_login(user)
    page = client.get(path)
    assert page.status_code == 200 and b'id="tlScroll"' in page.content and b"{% verbatim %}" not in page.content
    assert client.get(f"/en/studio/{done_job.uid}/editor/en/").status_code == 404
    theirs = Job.objects.create(owner=superuser, src_lang="uz", target_langs=["ru"], state=Job.State.DONE)
    assert client.get(f"/en/studio/{theirs.uid}/editor/ru/").status_code == 404


def test_deleting_a_job_removes_the_editors_files(api, done_job):
    Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)
    e = Editor.objects.get(job=done_job)
    for name in ("voice.m4a", "ru/state.json", "ru/clips/L001.0a.flac"):
        default_storage.save(f"{e.prefix}{name}", __import__("io").BytesIO(b"x"))
    assert api.delete(f"/api/v1/dubbing/jobs/{done_job.uid}/").status_code == 204
    assert not default_storage.exists(f"{e.prefix}ru/clips/L001.0a.flac")
    assert not default_storage.exists(f"{e.prefix}voice.m4a")


# --- the GPU host's side ------------------------------------------------------------------------------------------


@pytest.fixture
def session(done_job, tmp_path):
    """An editor of a finished job on a host whose scripts are not run: every command is only written down."""
    e = Editor.objects.create(
        job=done_job, lang="ru", state=Editor.State.READY, edits={"lines": {"L001": {"text": "да"}}}
    )
    with override_settings(DUBBING_BENCH_DIR=str(tmp_path), DUBBING_SCRIPTS_DIR="/scripts"):
        s = editing.Session(e)
        s.DUB.mkdir(parents=True)
        s.ran = []
        s.sh = lambda cmd, env=None: s.ran.append([Path(str(c)).name if "/" in str(c) else str(c) for c in cmd])
        s.r.media = lambda: "source.mp4"
        yield s


def queue(editor, *items):
    editor.queue = [{"id": f"q{n}", **item} for n, item in enumerate(items)]
    editor.save()
    return [q["id"] for q in editor.queue]


def test_voicing_runs_the_pipelines_own_scripts_for_those_lines(session):
    ids = queue(session.e, {"action": "voice", "lines": ["L001", "L007"]})
    with mock.patch("dubbing.editing.resources") as res, mock.patch("dubbing.editing.notify_editor"):
        assert session.run(ids[0]) == "done"
    names = [cmd[1] for cmd in session.ran]
    assert names == ["dub_episode_tts.py", "dub_mix.py", "dub_editor.py"]
    tts, mix, state = session.ran
    assert tts[tts.index("--only") + 1] == "L001,L007" and "--edits" in tts and tts[0] == "python"
    assert mix[mix.index("--only") + 1] == "L001,L007" and "--editor" in mix and "--no-outputs" not in mix
    assert state[2] == "state"
    assert res.acquire.call_args[0][:2] == ("gpu", 10) and res.release.called  # the GPU, through the jobs' ledger
    assert json.loads(session.edits.read_text()) == {"lines": {"L001": {"text": "да"}}}
    e = Editor.objects.get(pk=session.e.pk)
    assert (e.queue, e.version, e.dirty, e.error) == ([], 1, True, "")


def test_waiting_voicing_requests_are_run_as_one(session):
    ids = queue(
        session.e,
        {"action": "voice", "lines": ["L001"]},
        {"action": "take", "line": "L004", "n": 1},
        {"action": "voice", "lines": ["L002", "L001"]},
    )
    with mock.patch("dubbing.editing.resources"), mock.patch("dubbing.editing.notify_editor"):
        assert session.run(ids[0]) == "done"
        assert session.ran[0][session.ran[0].index("--only") + 1] == "L001,L002"
        assert [q["action"] for q in Editor.objects.get(pk=session.e.pk).queue] == ["take"]
        assert editing.Session(session.e).run(ids[2]) == "gone"  # its lines went with the first one


def test_a_failed_request_says_why_and_the_next_one_runs(session):
    ids = queue(session.e, {"action": "voice", "lines": ["L001"]}, {"action": "take", "line": "L001", "n": 1})

    def boom(cmd, env=None):
        raise editing.StepError("exit code 1\nCUDA out of memory")

    session.sh = boom
    with mock.patch("dubbing.editing.resources"), mock.patch("dubbing.editing.notify_editor"):
        assert session.run(ids[0]) == "failed"
    e = Editor.objects.get(pk=session.e.pk)
    assert "CUDA out of memory" in e.error and e.version == 0 and [q["action"] for q in e.queue] == ["take"]
    assert e.state == Editor.State.READY  # what was there still plays


def test_preparing_and_building(session, done_job):
    Editor.objects.filter(pk=session.e.pk).update(state=Editor.State.PREPARING, revision=3, dirty=True)
    ids = queue(Editor.objects.get(pk=session.e.pk), {"action": "prepare"}, {"action": "build"})
    published = []
    session.r.publish_outputs = lambda only=None: published.append(only)
    with (
        mock.patch("dubbing.editing.resources"),
        mock.patch("dubbing.editing.notify_editor"),
        mock.patch("dubbing.editing.notify") as told,
    ):
        assert session.run(ids[0]) == "done"
        mix, state = session.ran
        assert "--no-outputs" in mix and state[2] == "prepare"
        e = Editor.objects.get(pk=session.e.pk)
        assert e.state == Editor.State.READY and e.dirty  # preparing changes nothing in the video
        session.ran.clear()
        assert session.run(ids[1]) == "done"
    assert [cmd[1] for cmd in session.ran] == ["dub_mix.py", "dub_episode_page.py", "dub_editor.py"]
    assert "--no-outputs" not in session.ran[0] and "--only" not in session.ran[0]
    assert published == ["ru"] and told.called  # only this language's files are replaced; the studio page is told
    e = Editor.objects.get(pk=session.e.pk)
    assert not e.dirty and e.version == 2


def test_a_change_made_while_the_video_is_built_is_still_owed(session):
    Editor.objects.filter(pk=session.e.pk).update(revision=3, dirty=True)
    ids = queue(Editor.objects.get(pk=session.e.pk), {"action": "build"})
    session.r.publish_outputs = lambda only=None: Editor.objects.filter(pk=session.e.pk).update(revision=4)
    with (
        mock.patch("dubbing.editing.resources"),
        mock.patch("dubbing.editing.notify_editor"),
        mock.patch("dubbing.editing.notify"),
    ):
        session.run(ids[0])
    assert Editor.objects.get(pk=session.e.pk).dirty


def test_files_are_sent_once_and_the_state_every_time(session):
    ed = session.ED
    (ed / "ru/clips").mkdir(parents=True)
    (ed / "voice.m4a").write_bytes(b"voice")
    (ed / "ru/clips/L001.0a1b.flac").write_bytes(b"clip")
    (ed / "ru/state.json").write_text('{"v": 1}')
    (ed / "ru/placed.json").write_text("{}")  # the host's own notes
    (ed / "voice.part.m4a").write_bytes(b"half")  # still being written
    assert session.upload() == 3
    prefix = session.e.prefix
    assert default_storage.open(f"{prefix}ru/clips/L001.0a1b.flac").read() == b"clip"
    assert not default_storage.exists(f"{prefix}ru/placed.json") and not default_storage.exists(
        f"{prefix}voice.part.m4a"
    )
    (ed / "ru/state.json").write_text('{"v": 2}')
    (ed / "ru/clips/L002.ffff.flac").write_bytes(b"new")
    assert session.upload() == 2  # the new clip and the state; the rest is there already
    assert default_storage.open(f"{prefix}ru/state.json").read() == b'{"v": 2}'


def test_requests_cut_off_by_a_restart_are_sent_again(done_job, sent):
    e = Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)
    e.queue = [{"id": "a", "action": "voice", "lines": ["L001"], "running": True}, {"id": "b", "action": "build"}]
    e.save()
    assert editing.requeue_waiting() == 2
    assert [c.args for c in sent.call_args_list] == [(e.pk, "a"), (e.pk, "b")]
    assert not any(q.get("running") for q in Editor.objects.get(pk=e.pk).queue)


def test_only_one_languages_files_are_replaced(done_job, tmp_path):
    from dubbing import runner as runner_mod

    with override_settings(DUBBING_BENCH_DIR=str(tmp_path)):
        r = runner_mod.Runner(done_job)
        r.DUB.mkdir(parents=True)
        done_job.title = "ep"
        for lang in ("ru", "tr"):
            (r.DUB / f"dub_{lang}.m4a").write_bytes(lang.encode())
        r.publish_outputs()
        (r.DUB / "dub_ru.m4a").write_bytes(b"ru again")
        before = {o.lang: o.pk for o in JobOutput.objects.filter(job=done_job)}
        r.publish_outputs("ru")
    after = {o.lang: o for o in JobOutput.objects.filter(job=done_job)}
    assert after["tr"].pk == before["tr"] and after["ru"].pk != before["ru"]
    assert after["ru"].file.read() == b"ru again"


def test_the_editor_page_is_told_live(user, done_job):
    from asgiref.sync import async_to_sync, sync_to_async
    from channels.testing import WebsocketCommunicator

    from dubbing.consumers import JobsConsumer
    from dubbing.realtime import notify_editor

    e = Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)

    async def scenario():
        comm = WebsocketCommunicator(JobsConsumer.as_asgi(), "/ws/dubbing/")
        comm.scope["user"] = user
        assert (await comm.connect())[0]
        await comm.receive_json_from()  # the job list
        await comm.receive_json_from()  # the host
        await comm.send_json_to({"edit": {"uid": str(done_job.uid), "lang": "ru"}})
        first = await comm.receive_json_from()
        assert first["type"] == "editor" and first["editor"]["state"] == "ready"
        await sync_to_async(Editor.objects.filter(pk=e.pk).update)(progress="voicing 1/2", version=5)
        await sync_to_async(notify_editor)(e)
        m = await comm.receive_json_from()
        assert m["editor"]["progress"] == "voicing 1/2" and m["editor"]["version"] == 5
        await comm.send_json_to({"edit": {"uid": str(done_job.uid), "lang": "tr"}})  # not opened: nothing comes
        await sync_to_async(notify_editor)(e)
        assert await comm.receive_nothing(timeout=0.3)
        await comm.disconnect()

    async_to_sync(scenario)()


# --- the mix: a line in its place ---------------------------------------------------------------------------------


def test_a_take_longer_than_its_window_is_sped_up_then_cut(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soxr")
    place = gpu_script("dub_place", monkeypatch)
    sr = 24000
    y = (0.1 * np.sin(2 * np.pi * 200 * np.arange(2 * sr) / sr)).astype(np.float32)  # 2 s
    monkeypatch.setattr(place, "speed_up", lambda y, rate, sr: y[: int(len(y) / rate)])  # no ffmpeg in the tests
    clip, note = place.place(y, sr, 44100, window_s=3.0, loud=0.2)
    assert note == {"speed": 1.0, "cut_s": 0.0, "gain_db": pytest.approx(9.0, abs=0.2)} and len(clip) == 2 * 44100
    assert place.rms(clip) == pytest.approx(0.2, rel=0.03)  # as loud as the original line
    clip, note = place.place(y, sr, 44100, window_s=1.8, loud=0.0)
    assert note["speed"] == pytest.approx(1.111, abs=0.001) and note["cut_s"] == 0 and note["gain_db"] is None
    clip, note = place.place(y, sr, 44100, window_s=1.0, loud=0.0, extra_db=-6)
    assert note["speed"] == 1.15 and note["cut_s"] == pytest.approx(2 / 1.15 - 1.3, abs=0.02)
    assert len(clip) == int(1.3 * 44100)  # its window and the 0.3 s it may run into the next line
    lines = [{"at": 1.0, "until": 2.0}, {"at": 2.4, "until": 3.0, "mode": "mute"}, {"at": 4.0, "until": 5.0}]
    assert place.window_end(lines[0], lines) == 3.95  # a silenced line is nothing to run into
    assert place.window_end(lines[2], lines) == pytest.approx(14.95)
    assert place.outline(np.ones(480, np.float32) * 0.25, 24000) == [127]


# --- one voice from line to line: its colour and its pitch --------------------------------------------------------


def test_a_clip_is_brought_to_its_characters_colour(monkeypatch):
    np = pytest.importorskip("numpy")
    tone = gpu_script("dub_tone", monkeypatch)
    sr = 24000
    t = np.arange(3 * sr) / sr

    def voice(lows, highs):  # harmonics of 120 Hz, the low ones and the high ones at their own levels
        return sum(
            (lows if k * 120 < 500 else highs) * np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 50)
        ).astype(np.float32)

    full, thin = voice(1.0, 0.3) * 0.05, voice(0.2, 0.6) * 0.05
    target, now = tone.colour(full, sr), tone.colour(thin, sr)
    assert target[0] - target[4] > now[0] - now[4] + 10  # the thin one has 10 dB less of the lows
    fixed = tone.recolour(thin, sr, target)
    assert len(fixed) == len(thin) and tone.apart(tone.colour(fixed, sr), target) < 0.4 * tone.apart(now, target)
    part = tone.recolour(thin, sr, target, share=0.5, most=5.0)  # a take: part of the way, a few dB an octave
    assert (
        tone.apart(tone.colour(fixed, sr), target) < tone.apart(tone.colour(part, sr), target) < tone.apart(now, target)
    )
    assert tone.colour(thin[:1000], sr) is None and tone.recolour(thin[:1000], sr, target) is not None
    assert tone.recolour(thin, sr, None) is thin and tone.apart(None, target) is None
    assert tone.colour(thin, 8000) is None  # a rate that does not reach the top octave


def test_the_pitch_is_nudged_not_pulled(monkeypatch):
    pytest.importorskip("librosa")
    pitch = gpu_script("dub_pitch", monkeypatch)
    # half of the actor's rise or fall against the character's speaking pitch is asked of the take
    assert pitch.aimed(230, 230, "woman") == 230
    assert pitch.aimed(290, 226, "woman") == pytest.approx(226 * (290 / 226) ** 0.5)
    assert pitch.aimed(590, 398, "woman") == pytest.approx(1.35 * 250)  # she only cries: still not above a voice
    assert pitch.aimed(None, 230, "woman") == 230 and pitch.aimed(300, None) == 300
    # a take within 15 % stays; another is brought back inside, not to the pitch itself
    assert pitch.step_to(220, 240) == 1.0 and pitch.step_to(240, 215) == 1.0
    up = pitch.step_to(200, 250)
    assert 1.0 < up < 250 / 200 and 250 / (200 * up) < pitch.OFF
    down = pitch.step_to(300, 230)
    assert 230 / 300 < down < 1.0 and (300 * down) / 230 < pitch.OFF
    assert pitch.step_to(100, 200) == pitch.SHIFT and pitch.step_to(400, 200) == pytest.approx(1 / pitch.SHIFT)


# --- the editor's files, made by the pipeline's own scripts on a film of three lines ------------------------------


def test_the_scripts_make_what_the_editor_plays(tmp_path):
    """dub_mix.py --editor and dub_editor.py on a made-up set: every dubbed line as a clip, where the original voice
    is silent, and the state the page reads; then a line moved and reworded in the editor."""
    import subprocess
    import sys

    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("soxr")
    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    d = tmp_path / "dub"
    (d / "stems").mkdir(parents=True)
    (d / "tts/ru").mkdir(parents=True)
    (d / "tts/refs").mkdir()

    def tone(hz, seconds, sr):
        return (0.2 * np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr)).astype(np.float32)

    voice = np.zeros(9 * 44100, np.float32)
    lines = [("L001", "CHR_01", 1.0, 3.0), ("L002", "CHR_02", 4.0, 5.0), ("L003", "CHR_01", 6.0, 7.5)]
    for _, _, a, b in lines:
        voice[int(a * 44100) : int(b * 44100)] = tone(150, b - a, 44100)
    sf.write(d / "stems/vocals_44k.wav", voice, 44100)
    sf.write(d / "stems/vocals_16k.wav", voice[:: 44100 // 16000][: 9 * 16000], 16000)
    sf.write(d / "stems/background_44k.wav", np.stack([tone(60, 9, 44100) * 0.1] * 2, 1), 44100)
    words = [{"word": f"w{n}", "start": a, "end": b} for n, (_, _, a, b) in enumerate(lines)]
    (tmp_path / "words.json").write_text(json.dumps(words))
    manifest = {
        "name": "film",
        "lang": "uz",
        "source": {"episode": "Film", "transcript": str(tmp_path / "words.json")},
        "lines": [
            {"id": i, "speaker": s, "start": a, "end": b, "dur": b - a, "text_src": f"soz {i}", "song": i == "L002"}
            for i, s, a, b in lines
        ],
    }
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "roles.json").write_text(json.dumps({"CHR_01": "Aziz, a businessman, a man", "CHR_02": "Singer, a woman"}))
    log = {"results": [{"id": i, "lang": "ru", "text": f"слова {i}"} for i in ("L001", "L003")]}
    (d / "translate_glm_ru_log.json").write_text(json.dumps(log))
    for i in ("L001", "L003"):
        sf.write(d / f"tts/ru/{i}.wav", tone(140, 1.2, 24000), 24000)
    sf.write(d / "tts/refs/L001.wav", tone(150, 2.0, 44100), 44100)
    run = {"ref": "mid:L001", "cer": 0.0, "edge_misses": 0, "heard": "слова", "audio_s": 1.2, "error": None}
    runs = {
        "translations": "translate_glm_ru_log.json",
        "max_cer": 0.15,
        "kept_original": ["L002"],
        "samples": {"aziz": {"mid": ["L001"]}},
        "runs": [{"id": "L001", **run}, {"id": "L003", **run, "cer": 0.4}],
    }
    (d / "tts/ru/runs.json").write_text(json.dumps(runs))

    def script(name, *args):
        out = subprocess.run(
            [sys.executable, str(scripts / name), *map(str, args)], capture_output=True, text=True, cwd=scripts
        )
        assert out.returncode == 0, out.stderr[-2000:]

    script(
        "dub_mix.py", d, "ru", "none.mp4", "--translations", d / "translate_glm_ru_log.json", "--editor", "--no-outputs"
    )
    placed = json.loads((d / "editor/ru/placed.json").read_text())
    assert set(placed["lines"]) == {"L001", "L003"} and not (d / "dub_ru.wav").exists()  # the video is not touched
    assert placed["lines"]["L001"]["at"] == 1.0 and placed["lines"]["L001"]["dur"] == pytest.approx(1.2, abs=0.1)
    assert (d / "editor/ru" / placed["lines"]["L001"]["file"]).exists() and len(placed["lines"]["L001"]["peaks"]) > 40
    assert len(placed["mutes"]) == 2 and placed["mutes"][0][0] < 1.0 and placed["mutes"][0][1] > 2.5
    assert not any(a <= 4.5 <= b for a, b in placed["mutes"])  # the song keeps its original voice
    assert placed["typical"] > 0.05  # how loud a line is: for a line added later

    script("dub_editor.py", "state", d, "ru")
    state = json.loads((d / "editor/ru/state.json").read_text())
    rows = {r["id"]: r for r in state["lines"]}
    assert [c["name"] for c in state["characters"]] == ["Aziz", "Singer"] and state["labels"] == {
        "CHR_01": "CHR_01",
        "CHR_02": "CHR_02",
    }
    assert state["characters"][0]["gender"] == "man" and state["characters"][0]["about"] == "a businessman"
    assert state["characters"][0]["samples"] == ["mid:L001"] and state["samples"]["mid:L001"]["kind"] == "mid"
    assert (d / "editor/ru" / state["samples"]["mid:L001"]["file"]).exists()
    assert (rows["L002"]["state"], rows["L002"]["why"], rows["L002"]["auto"], rows["L002"]["muted"]) == (
        "original",
        "song",
        "original",
        False,
    )
    assert rows["L001"]["state"] == "dub" and rows["L001"]["muted"] and rows["L001"]["clip"]["at"] == 1.0
    assert rows["L001"]["take"]["recipe"] == {"text": "слова L001", "speaker": "CHR_01", "sample": None, "pitch": 1.0}
    assert rows["L003"]["take"]["unclear"] and not rows["L001"]["take"]["unclear"]
    assert state["counts"] == {"lines": 3, "dubbed": 2, "todo": 0, "unclear": 1}

    edits = {
        "lines": {"L003": {"at": 6.6, "until": 8.1, "text": "другие слова", "speaker": "NEW_1"}},
        "roles": {"NEW_1": "Guard, a man"},
    }
    (d / "edits_ru.json").write_text(json.dumps(edits))
    args = (d, "ru", "none.mp4", "--translations", d / "translate_glm_ru_log.json", "--edits", d / "edits_ru.json")
    script("dub_mix.py", *args, "--editor", "--only", "L003")
    again = json.loads((d / "editor/ru/placed.json").read_text())
    assert again["lines"]["L003"]["at"] == 6.6 and again["lines"]["L001"]["file"] == placed["lines"]["L001"]["file"]
    script("dub_editor.py", "state", d, "ru", "--edits", d / "edits_ru.json")
    rows = {r["id"]: r for r in json.loads((d / "editor/ru/state.json").read_text())["lines"]}
    assert (rows["L003"]["text"], rows["L003"]["base"], rows["L003"]["at"]) == ("другие слова", "слова L003", 6.6)
    assert (rows["L003"]["label"], rows["L003"]["label0"], rows["L003"]["speaker"]) == ("NEW_1", "CHR_01", "NEW_1")
    assert (
        rows["L003"]["take"]["recipe"]["text"] == "слова L003"
    )  # the take still says the old words: the page marks it

    # the sound of a take cut by hand: the same take sits in the mix shorter, and the editor gets the whole take's
    # outline to draw the cut on
    edits["lines"]["L001"] = {"audio": {"head": 0.3, "tail": 0.3}}
    (d / "edits_ru.json").write_text(json.dumps(edits))
    script("dub_mix.py", *args, "--editor", "--only", "L001")
    cut = json.loads((d / "editor/ru/placed.json").read_text())["lines"]["L001"]
    assert (
        cut["dur"] == pytest.approx(placed["lines"]["L001"]["dur"] - 0.6, abs=0.05)
        and cut["file"] != placed["lines"]["L001"]["file"]
    )
    assert cut["take"]["dur"] == pytest.approx(placed["lines"]["L001"]["dur"], abs=0.05) and len(
        cut["take"]["peaks"]
    ) > len(cut["peaks"])
    script("dub_editor.py", "state", d, "ru", "--edits", d / "edits_ru.json")
    row = next(r for r in json.loads((d / "editor/ru/state.json").read_text())["lines"] if r["id"] == "L001")
    assert (
        row["clip"]["take"]["dur"] == cut["take"]["dur"] and row["take"]["recipe"]["text"] == "слова L001"
    )  # not stale


def test_a_take_is_still_the_voice_of_the_one_it_was_made_for(tmp_path):
    """A job voiced before the one-sample voicing: its takes say "speaker0" - the first of their character's six
    clips - and the list of those clips is gone from runs.json once a line was voiced again. A line given to another
    character keeps the take it has, so the editor must show (and the voice picker take) the clip of the character
    the take was made for, not the new one's; which line that clip was cut from is told by its length."""
    import subprocess
    import sys

    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    d, sr = tmp_path / "dub", 44100
    (d / "tts/ru/refs").mkdir(parents=True)  # a line was voiced again since: the language has refs of its own
    (d / "tts/refs").mkdir()
    (d / "stems").mkdir()
    sf.write(d / "stems/vocals_16k.wav", np.zeros(10 * 16000, np.float32), 16000)
    lines = [("L001", "CHR_01", 1.0, 2.2), ("L002", "CHR_02", 4.0, 5.0), ("L003", "CHR_01", 6.0, 7.5)]

    def write(rows):
        manifest = {
            "name": "film",
            "lang": "uz",
            "source": {"episode": "Film"},
            "lines": [{"id": i, "speaker": s, "start": a, "end": b, "text_src": f"soz {i}"} for i, s, a, b in rows],
        }
        (d / "manifest.json").write_text(json.dumps(manifest))

    write(lines)
    (d / "roles.json").write_text(json.dumps({"CHR_01": "Hostage, a woman", "CHR_02": "Barno, a woman"}))
    log = {"results": [{"id": i, "lang": "ru", "text": f"слова {i}"} for i, *_ in lines]}
    (d / "translate_glm_ru_log.json").write_text(json.dumps(log))
    # the hostage's first clip: her line L003 with 0.6 s around it, as the voicing cut it
    frames = int(0.15 * sr) + int((7.5 + 0.1) * sr) - int((6.0 - 0.05) * sr) + int(0.3 * sr)
    sf.write(d / "tts/refs/hostage_0.wav", np.zeros(frames, np.float32), sr)
    run = {"cer": 0.0, "edge_misses": 0, "heard": "слова", "audio_s": 1.0, "error": None}
    runs = {
        "translations": "translate_glm_ru_log.json",
        "max_cer": 0.15,
        "samples": {"hostage": {"mid": ["L003"]}, "barno": {"mid": ["L002"]}},
        "runs": [{"id": "L001", "ref": "speaker0", **run}, {"id": "L002", "ref": "mid:L002", **run}],
    }
    (d / "tts/ru/runs.json").write_text(json.dumps(runs))
    (d / "edits_ru.json").write_text(json.dumps({"lines": {"L001": {"speaker": "CHR_02"}}}))  # now Barno says it

    def state():
        out = subprocess.run(
            [
                sys.executable,
                str(scripts / "dub_editor.py"),
                "state",
                str(d),
                "ru",
                "--edits",
                str(d / "edits_ru.json"),
            ],
            capture_output=True,
            text=True,
            cwd=scripts,
        )
        assert out.returncode == 0, out.stderr[-2000:]
        return json.loads((d / "editor/ru/state.json").read_text())

    got = state()
    row = next(r for r in got["lines"] if r["id"] == "L001")
    assert (row["label"], row["label0"]) == ("CHR_02", "CHR_01") and row["take"]["sample"] == "speaker0:hostage"
    clip = got["samples"]["speaker0:hostage"]
    assert (clip["line"], clip["start"], clip["end"]) == ("L003", 6.0, 7.5) and (
        d / "editor/ru" / clip["file"]
    ).exists()
    assert "speaker0:barno" not in got["samples"]

    write([*lines, ("L004", "CHR_01", 8.0, 9.5)])  # two of her lines are that long: which one it was cannot be told
    clip = state()["samples"]["speaker0:hostage"]
    assert "line" not in clip and (d / "editor/ru" / clip["file"]).exists()


# --- the studio's steps again, for a part of the episode ---------------------------------------------------------


def test_corrected_words_hidden_lines_and_lines_that_wait_for_a_translation(monkeypatch):
    edits = gpu_script("dub_edits", monkeypatch)
    e = edits.load("")
    e["lines"] = {"L001": {"src": " assalomu alaykum "}, "L003": {"mode": "mute", "hidden": True}}
    e["added"] = {"R001": {"start": 6.0, "end": 6.4, "speaker": "CHR_02", "text": "", "text_src": "ha"}}
    lines, words = edits.apply(LINES, {"L001": "привет"}, e)
    by = {x["id"]: x for x in lines}
    assert list(by) == ["L001", "L002", "L003"]  # R001 has no words in this language yet: nothing to voice
    assert by["L001"]["text_src"] == "assalomu alaykum" and by["L001"]["src_edited"] and by["L003"]["hidden"]
    assert LINES[0]["text_src"] == "salom"
    lines, words = edits.apply(LINES, {"L001": "привет"}, e, untranslated=True)  # what the translation is asked for
    assert [x["id"] for x in lines] == ["L001", "L002", "L003", "R001"] and "R001" not in words
    assert [x["id"] for x in edits.inside(lines, 0.5, 5.5)] == ["L001", "L002"]
    assert [x["id"] for x in edits.inside(lines, 5.5, 7.0)] == ["R001"]  # a hidden line is nobody's
    assert edits.fresh_id("R", {"R001", "R007", "N012", "L003"}) == "R008" and edits.fresh_id("N", set()) == "N001"
    people, of = edits.cast(lines, {"CHR_01": "Aziz, a man", "CHR_02": "Aziz", "NEW_1": "Guard, a man"})
    assert of == {"CHR_01": "aziz", "CHR_02": "aziz", "NEW_1": "guard"}  # two labels of one name are one character
    assert people["aziz"]["labels"] == ["CHR_01", "CHR_02"] and people["aziz"]["id"] == "CHR_01"


def test_what_a_step_found_is_laid_over_the_edits():
    before = {
        "lines": {"L001": {"text": "да", "speaker": "CHR_02"}},
        "added": {"N001": {"start": 1, "end": 2, "text": "эй"}},
    }
    delta = {
        "lines": {"L001": {"speaker": None, "text": "нет"}, "L002": {"mode": "mute", "hidden": True}},
        "added": {"N001": None, "R001": {"start": 3, "end": 4, "text": "", "text_src": "ha"}, "R002": {"text": "ой"}},
    }
    got = editing.merge_edits(before, delta)
    assert got["lines"] == {"L001": {"text": "нет"}, "L002": {"mode": "mute", "hidden": True}}
    assert got["added"] == {"R001": {"start": 3, "end": 4, "text": "", "text_src": "ha"}, "R002": {"text": "ой"}}
    assert before["lines"]["L001"] == {"text": "да", "speaker": "CHR_02"} and "N001" in before["added"]
    # a line that waits for its translation is a line; words for a line that is gone meanwhile are nothing
    assert set(clean_edits(got)["added"]) == {"R001"}
    kept = clean_edits({"lines": {"L001": {"src": " to'g'ri "}}, "added": {"N001": {"start": 1, "end": 2, "text": ""}}})
    assert kept["lines"] == {"L001": {"src": "to'g'ri"}}
    assert kept["added"] == {"N001": {"text": "", "start": 1.0, "end": 2.0}}


def test_steps_are_asked_for_a_stretch_or_for_lines(api, done_job, sent, django_capture_on_commit_callbacks):
    Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)
    bad = (
        {},
        {"steps": ["voice"]},  # for what?
        {"steps": ["sing"], "start": 1, "end": 5},
        {"steps": [], "start": 1, "end": 5},
        {"steps": ["hear"], "lines": []},
        {"steps": ["hear"], "start": 0, "end": 3600},  # a whole episode is a job, not an edit
        {"steps": ["voice"], "start": 5, "end": 5.1},
        {"steps": ["voice"], "lines": ["../x"]},
    )
    for body in bad:
        assert api.post(url(done_job, verb="redo"), body, format="json").status_code == 400, body
    with django_capture_on_commit_callbacks(execute=True):
        body = {"steps": ["voice", "hear", "translate"], "start": 61.234, "end": 75}
        api.post(url(done_job, verb="redo"), body, format="json")
        api.post(url(done_job, verb="redo"), {"steps": ["who"], "lines": ["L002", "L002", "R001"]}, format="json")
        body = {"steps": ["voice", "translate", "hear"], "lines": ["N001"]}  # a line added where the dub passed
        r = api.post(url(done_job, verb="redo"), body, format="json")
    assert [(q["action"], q["steps"], q.get("start"), q.get("end"), q.get("lines")) for q in r.data["queue"]] == [
        ("redo", ["hear", "translate", "voice"], 61.23, 75.0, None),  # in the order the studio does them
        ("redo", ["who"], None, None, ["L002", "R001"]),
        ("redo", ["hear", "translate", "voice"], None, None, ["N001"]),
    ]
    assert sent.call_count == 3 and r.data["result"] == {}


def redo_host(session, heard=((), ("P000",))):
    """The scripts of a `redo` request, written down and answered: what each would leave in the work folder."""
    (session.r.C).mkdir(parents=True)
    (session.r.C / "audio_16k.wav").write_bytes(b"")
    (session.DUB / "stems").mkdir()
    (session.DUB / "stems/vocals_16k.wav").write_bytes(b"")
    tries = iter(heard)
    new = {"start": 11.0, "end": 12.5, "speaker": "CHR_01", "text": "", "text_src": "ha"}
    answers = {
        "lines": {
            "lines": {"L001": {"src": "salom"}},
            "added": {"R001": new},
            "counts": {"heard": 1, "reworded": 1, "same": 0, "unheard": 0},
        },
        "who": {"added": {"R001": {"speaker": "CHR_02"}}, "counts": {"checked": 1, "moved": 1}},
        "texts": {"added": {"R001": {"text": "да"}}, "counts": {"translated": 1, "untranslated": 0}},
    }

    def sh(cmd, env=None):
        names = [Path(str(c)).name if "/" in str(c) else str(c) for c in cmd]
        session.ran.append(names)
        calls = {"call_log": [{"prompt_tokens": 100, "tokens": 20, "reasoning_tokens": 5}]}
        if names[1] == "dub_translate_scene.py":
            (session.DUB / "translate_editor_ru_log.json").write_text(json.dumps(calls))
        if names[1] == "dub_who.py":  # the LLM reads the script and names the speakers
            work = Path(str(cmd[4]))
            work.mkdir(parents=True, exist_ok=True)
            (work / "delta.json").write_text(json.dumps(answers["who"]))
            (work / "who_log.json").write_text(json.dumps(calls))
        if names[1] != "dub_redo.py":
            return
        work = Path(str(cmd[5]))
        work.mkdir(parents=True, exist_ok=True)
        if names[2] == "heard":
            (work / "phrases.json").write_text(json.dumps({"phrases": list(next(tries))}))
        elif names[2] == "target":
            (work / "target.json").write_text(json.dumps(["R001"]))
        elif names[2] in answers:
            (work / "delta.json").write_text(json.dumps(answers[names[2]]))

    session.sh = sh


def test_the_steps_run_the_pipelines_scripts_and_change_the_edits(session):
    from dubbing.models import LLMUsage

    steps = ["hear", "who", "translate", "voice"]
    ids = queue(session.e, {"action": "redo", "steps": steps, "start": 10.0, "end": 20.0})
    redo_host(session)
    with (
        mock.patch("dubbing.editing.resources") as res,
        mock.patch("dubbing.editing.notify_editor"),
        mock.patch("dubbing.editing.llm_up", return_value=True),
    ):
        assert session.run(ids[0]) == "done"
    ran = [(c[1], c[2]) if c[1] == "dub_redo.py" else c[1] for c in session.ran]
    assert ran == [
        ("dub_redo.py", "cut"),  # the sound of the video, as the job heard it: nothing there
        "asr_words.py",
        ("dub_redo.py", "heard"),
        ("dub_redo.py", "cut"),  # the voice stem
        "asr_words.py",
        ("dub_redo.py", "heard"),
        ("dub_redo.py", "lines"),
        "dub_who.py",  # who says what, from the script
        ("dub_redo.py", "target"),
        "dub_translate_scene.py",
        ("dub_redo.py", "texts"),
        ("dub_redo.py", "target"),
        "dub_episode_tts.py",
        "dub_mix.py",
        "dub_editor.py",
    ]
    cuts = [c for c in session.ran if c[1:3] == ["dub_redo.py", "cut"]]
    assert [c[c.index("--audio") + 1] for c in cuts] == ["audio_16k.wav", "vocals_16k.wav"]
    assert cuts[0][cuts[0].index("--start") + 1 :][:3] == ["10.0", "--end", "20.0"]
    translate = next(c for c in session.ran if c[1] == "dub_translate_scene.py")
    assert translate[translate.index("--only") + 1] == "R001" and translate[translate.index("--tag") + 1] == "editor_ru"
    voice = next(c for c in session.ran if c[1] == "dub_episode_tts.py")
    assert voice[voice.index("--only") + 1] == "R001"
    assert [c[0][:2] for c in res.acquire.call_args_list] == [("gpu", 8), ("gpu", 8), ("gpu", 10)]
    e = Editor.objects.get(pk=session.e.pk)
    assert e.edits["lines"] == {"L001": {"text": "да", "src": "salom"}}  # the person's own edit stays
    new = {"start": 11.0, "end": 12.5, "speaker": "CHR_02", "text": "да", "text_src": "ha"}
    assert e.edits["added"] == {"R001": new}
    assert (e.revision, e.version, e.dirty, e.error, e.queue) == (3, 1, True, "", [])  # a revision a step
    assert e.result["steps"] == steps and not e.result["error"] and e.result["id"] == ids[0]
    assert e.result["counts"] == {
        **{"heard": 1, "reworded": 1, "same": 0, "unheard": 0, "checked": 1, "moved": 1},
        **{"translated": 1, "untranslated": 0, "voiced": 1},
    }
    assert json.loads(session.edits.read_text())["added"]["R001"]["text"] == "да"  # what the voicing read
    assert not list((session.DUB / "redo").iterdir())
    spent = LLMUsage.objects.get(job_uid=session.job.uid, step="editor:ru")
    assert (spent.requests, spent.prompt_tokens, spent.completion_tokens) == (2, 200, 40)  # who speaks, the words


def test_nothing_heard_changes_nothing(session):
    ids = queue(session.e, {"action": "redo", "steps": ["hear"], "start": 10.0, "end": 20.0})
    redo_host(session, heard=((), ()))
    with mock.patch("dubbing.editing.resources"), mock.patch("dubbing.editing.notify_editor"):
        assert session.run(ids[0]) == "done"
    e = Editor.objects.get(pk=session.e.pk)
    assert e.result["counts"] == {"heard": 0} and e.revision == 0 and e.edits == {"lines": {"L001": {"text": "да"}}}
    assert not any(c[1:3] == ["dub_redo.py", "lines"] for c in session.ran)


def test_a_failed_step_keeps_what_the_steps_before_it_did(session):
    waits = {"start": 11.0, "end": 12.5, "speaker": "CHR_01", "text": "", "text_src": "ha"}
    Editor.objects.filter(pk=session.e.pk).update(edits={"added": {"R001": waits}})
    ids = queue(
        Editor.objects.get(pk=session.e.pk), {"action": "redo", "steps": ["who", "translate"], "lines": ["R001"]}
    )
    redo_host(session)
    with (
        mock.patch("dubbing.editing.resources"),
        mock.patch("dubbing.editing.notify_editor"),
        mock.patch("dubbing.editing.llm_up", side_effect=[True, False]),  # the LLM server goes away in between
    ):
        assert session.run(ids[0]) == "failed"
    e = Editor.objects.get(pk=session.e.pk)
    assert "LLM" in e.error and e.version == 0  # the files are as they were
    assert e.result["error"] and e.result["counts"] == {"checked": 1, "moved": 1}
    assert e.revision == 1 and e.edits["added"]["R001"] == {**waits, "speaker": "CHR_02"}  # who speaks was found
    assert not any(c[1] == "dub_translate_scene.py" for c in session.ran)
    part = next(c for c in session.ran if c[1] == "dub_who.py")
    assert part[part.index("--lines") + 1] == "R001" and "--start" not in part


def test_a_stretch_is_heard_again_and_makes_lines(tmp_path):
    """dub_redo.py on a made-up set, with the recognition's words written by hand: the stretch grows to the ends of
    the lines that give way, a word of a line that stays is not heard twice, the new line is said by whoever said
    the line that stood there; then what is asked about who speaks, what a step is for, and the new words."""
    import subprocess
    import sys

    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    d, w = tmp_path / "dub", tmp_path / "dub/redo/x"
    (d / "stems").mkdir(parents=True)
    sf.write(d / "stems/vocals_16k.wav", np.zeros(10 * 16000, np.float32), 16000)
    lines = [
        ("L001", "CHR_01", 1.0, 3.0),
        ("L002", "CHR_01", 4.0, 5.0),
        ("L003", "CHR_02", 6.0, 7.5),
        ("L004", "CHR_02", 8.0, 9.0),
    ]
    rows = [{"id": i, "speaker": s, "start": a, "end": b, "dur": b - a, "text_src": f"soz {i}"} for i, s, a, b in lines]
    (d / "manifest.json").write_text(json.dumps({"name": "film", "lang": "uz", "source": {}, "lines": rows}))
    (d / "roles.json").write_text(json.dumps({"CHR_01": "Aziz, a man", "CHR_02": "Barno, a woman"}))
    log = {"results": [{"id": i, "lang": "ru", "text": f"слова {i}"} for i in ("L001", "L002", "L003")]}
    (d / "translate_glm_ru_log.json").write_text(json.dumps(log))
    (d / "edits_ru.json").write_text("{}")
    common = ["--edits", str(d / "edits_ru.json"), "--translations", str(d / "translate_glm_ru_log.json")]

    def run(script, *args):
        cmd = [sys.executable, str(scripts / script), *map(str, args), *common]
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=scripts)
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout

    def redo(action, *args):
        return run("dub_redo.py", action, d, "ru", w, *args)

    def left(name):
        return json.loads((w / name).read_text())

    # the stretch 2.2-4.8: L002 has its middle in it and gives way (heard whole, to 5.0); L001 stays
    redo("cut", "--start", 2.2, "--end", 4.8, "--audio", d / "stems/vocals_16k.wav")
    cut = left("cut.json")
    assert (cut["start"], cut["end"], cut["offset"]) == (2.2, 5.0, 1.95) and len(left("segments.json")) == 1
    assert sf.info(str(w / "audio_16k.wav")).duration == pytest.approx(3.3, abs=0.01)
    heard = [("eski", 2.4, 2.8), ("yangi", 3.2, 3.5), ("gap.", 3.55, 3.8), ("Qoshiq", 4.1, 4.9)]
    words = [{"word": x, "start": a - cut["offset"], "end": b - cut["offset"]} for x, a, b in heard]
    (w / "words_ovoz.json").write_text(json.dumps(words))
    redo("heard", "--start", 2.2, "--end", 4.8)
    pieces = left("phrases.json")["phrases"]
    said = [(p["line"], " ".join(x["word"] for x in p["words"])) for p in pieces]
    assert said == [(None, "yangi gap."), ("L002", "Qoshiq")]  # "eski" is L001's, and L001 stays
    redo("lines", "--start", 2.2, "--end", 4.8)
    delta = left("delta.json")
    assert delta["lines"] == {"L002": {"src": "Qoshiq"}}  # the line keeps its place and its takes: other words
    new = {"start": 3.2, "end": 3.8, "speaker": "CHR_01", "text": "", "text_src": "yangi gap."}
    assert delta["added"] == {"R001": new}  # where nobody was recognised: a line, said by whoever speaks next
    assert delta["counts"] == {"heard": 1, "reworded": 1, "same": 0, "unheard": 0}
    # heard as it was (punctuation and capitals are no change), heard with another word, not heard this time (a
    # second hearing takes no line away)
    for said, change, counts in (
        (["Soz", "L002!"], {}, {"same": 1}),
        (["Soz", "L0O2"], {"L002": {"src": "Soz L0O2"}}, {"reworded": 1}),
        ([], {}, {"unheard": 1}),
    ):
        again = [{"word": x, "start": 2.1 + 0.45 * n, "end": 2.5 + 0.45 * n} for n, x in enumerate(said)]
        (w / "words_ovoz.json").write_text(json.dumps(again))
        redo("heard", "--start", 2.2, "--end", 4.8)
        redo("lines", "--start", 2.2, "--end", 4.8)
        counts = {"heard": 0, "reworded": 0, "same": 0, "unheard": 0, **counts}
        assert left("delta.json") == {"lines": change, "added": {}, "counts": counts}

    # lines named are heard by themselves: each one's own sound is cut out, a piece after a piece (L001 and L004
    # are 5 s apart), every word goes back to its moment of the episode, and what is said next to them is nobody's
    redo("cut", "--lines", "L004,L001", "--audio", d / "stems/vocals_16k.wav", "--most", 600)
    cut = left("cut.json")
    assert (cut["start"], cut["end"]) == (1.0, 9.0) and cut["pieces"] == [[0.0, 0.75], [2.5, 7.75]]
    assert [(c["start"], c["end"]) for c in left("segments.json")] == [(0.0, 2.5), (2.5, 4.0)]
    assert sf.info(str(w / "audio_16k.wav")).duration == pytest.approx(4.0, abs=0.01)
    in_cut = [("Birinchi", 0.4, 0.9), ("soz.", 1.0, 1.6), ("Chetda", 2.6, 2.7), ("Oxirgi", 2.9, 3.4), ("gap", 3.5, 3.7)]
    (w / "words_ovoz.json").write_text(json.dumps([{"word": x, "start": a, "end": b} for x, a, b in in_cut]))
    redo("heard", "--lines", "L004,L001")
    said = [(p["line"], p["start"], " ".join(x["word"] for x in p["words"])) for p in left("phrases.json")["phrases"]]
    assert said == [("L001", 1.15, "Birinchi soz."), ("L004", 8.15, "Oxirgi gap")]  # "Chetda" is before L004 starts
    redo("lines", "--lines", "L004,L001")
    delta = left("delta.json")
    assert delta["lines"] == {"L001": {"src": "Birinchi soz."}, "L004": {"src": "Oxirgi gap"}} and delta["added"] == {}
    assert delta["counts"] == {"heard": 0, "reworded": 2, "same": 0, "unheard": 0}
    cmd = [sys.executable, str(scripts / "dub_redo.py"), "cut", str(d), "ru", str(w), "--lines", "L001,L003,L004"]
    cmd += ["--audio", str(d / "stems/vocals_16k.wav"), "--most", "3", *common]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=scripts)
    assert out.returncode != 0 and "at most 3 s at once" in out.stderr  # an episode is a job, not an edit

    # who speaks is asked of the LLM that reads the script (dub_who.py): what it is sent for a stretch
    edits = {
        "added": {"R001": {"start": 3.2, "end": 3.9, "speaker": "CHR_01", "text": "", "text_src": "yangi gap."}},
        "lines": {"L004": {"mode": "mute", "hidden": True}},
    }
    (d / "edits_ru.json").write_text(json.dumps(edits))
    asked = run("dub_who.py", d, "ru", w, "--start", 2.5, "--end", 7, "--dry-run")
    assert "- CHR_01: Aziz, a man" in asked and "- CHR_02: Barno, a woman" in asked
    assert "00:01 CHR_01 Aziz: soz L001" in asked  # the script around the part
    for row in ("00:03 [?R001] CHR_01 Aziz: yangi gap.", "00:04 [?L002] CHR_01 Aziz: soz L002", "[?L003] CHR_02 Barno"):
        assert row in asked
    assert "L004" not in asked and "3 line(s) in doubt, 1 block(s) x 3 answers" in asked  # a hidden line is nobody's

    # what a step is for: the translation takes a line with original words, the voicing a line with words to say
    edits["lines"] = {"L001": {"mode": "original"}, "L003": {"at": 0.2, "until": 1.7}}
    (d / "edits_ru.json").write_text(json.dumps(edits))
    redo("target", "--start", 0, "--end", 5.5, "--for", "translate")
    assert left("target.json") == ["R001", "L002", "L003"]  # L003's dub was moved into the stretch; L001 is not dubbed
    redo("target", "--start", 0, "--end", 5.5, "--for", "voice")
    assert left("target.json") == ["L002", "L003"]  # R001 has nothing to say yet
    redo("target", "--lines", "L004,R001", "--for", "translate")
    assert left("target.json") == ["R001", "L004"]
    new = {"R001": {"ru": " новая реплика "}, "L004": {"ru": ""}}
    (d / "translations_editor_ru.json").write_text(json.dumps(new))
    redo("texts", "--new", d / "translations_editor_ru.json")
    delta = left("delta.json")
    assert delta["added"] == {"R001": {"text": "новая реплика"}} and delta["lines"] == {}
    assert delta["counts"] == {"translated": 1, "untranslated": 1}


def test_the_translation_of_named_lines_reads_the_edits(tmp_path):
    """dub_translate_scene.py --only --edits, up to the first request (--dry-run): only the named lines are asked for,
    with the original words as a person corrected them."""
    import subprocess
    import sys

    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    d = tmp_path / "dub"
    d.mkdir()
    rows = [
        {
            "id": f"L00{n}",
            "speaker": "CHR_01",
            "start": 2.0 * n,
            "end": 2.0 * n + 1.5,
            "dur": 1.5,
            "text_src": f"soz {n}",
            "emotion": "neutral",
            "context_before": "",
            "context_after": "",
        }
        for n in (1, 2, 3)
    ]
    (d / "manifest.json").write_text(json.dumps({"name": "film", "lang": "uz", "speakers": {}, "lines": rows}))
    (d / "roles.json").write_text(json.dumps({"CHR_01": "Aziz, a man"}))
    words = [{"word": f"soz{n}", "start": 2.0 * n + 0.1, "end": 2.0 * n + 1.0, "speaker": "CHR_01"} for n in (1, 2, 3)]
    (d / "words.json").write_text(json.dumps(words))
    edits = {
        "lines": {"L002": {"src": "togri soz", "speaker": "NEW_1"}},
        "added": {"R001": {"start": 9.0, "end": 10.0, "speaker": "CHR_01", "text": "", "text_src": "yangi gap"}},
        "roles": {"NEW_1": "Guard, a man"},
    }
    (d / "edits_ru.json").write_text(json.dumps(edits))
    cmd = [sys.executable, str(scripts / "dub_translate_scene.py"), str(d), "--src", "uz", "--langs", "ru"]
    cmd += ["--episode-script", str(d / "words.json"), "--roles", str(d / "roles.json"), "--count", "none"]
    cmd += ["--tag", "editor_ru", "--edits", str(d / "edits_ru.json"), "--only", "L002,R001", "--dry-run"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=scripts)
    assert out.returncode == 0, out.stderr[-2000:]
    asked = out.stdout.split("=== Translate these")[1]
    assert asked.startswith(" 2 marked lines into Russian")
    assert "- L002 at 00:04 | Guard [man]" in asked and "Uzbek: togri soz" in asked and "a person corrected" in asked
    assert "- R001 at 00:09 | Aziz [man]" in asked and "Uzbek: yangi gap" in asked
    assert "- L001" not in asked and "- L003" not in asked and "first request: 2 lines" in out.stdout
    assert not list(d.glob("translate_editor_ru*"))  # a dry run leaves nothing behind


def test_who_says_a_new_line_is_asked_at_once(session):
    """Words heard where no line stood: the new line's speaker is decided from the script right away; with the LLM
    server away the line keeps the speaker next to it and the request is still done."""
    ids = queue(
        session.e,
        {"action": "redo", "steps": ["hear"], "start": 10.0, "end": 20.0},
        {"action": "redo", "steps": ["hear"], "start": 10.0, "end": 20.0},
    )
    redo_host(session, heard=(("P000",), ("P000",)))
    with (
        mock.patch("dubbing.editing.resources"),
        mock.patch("dubbing.editing.notify_editor"),
        mock.patch("dubbing.editing.llm_up", side_effect=[True, False]),
    ):
        assert session.run(ids[0]) == "done"
        who = [c for c in session.ran if c[1] == "dub_who.py"]
        assert len(who) == 1 and who[0][who[0].index("--lines") + 1] == "R001" and "--start" not in who[0]
        e = Editor.objects.get(pk=session.e.pk)
        assert e.edits["added"]["R001"]["speaker"] == "CHR_02" and e.result["counts"]["moved"] == 1
        again = editing.Session(e)
        again.ran, again.sh, again.r.media = [], session.sh, lambda: "source.mp4"
        assert again.run(ids[1]) == "done"  # the LLM server is away: the recognition is not held up by it
    e = Editor.objects.get(pk=session.e.pk)
    assert e.error == "" and "moved" not in e.result["counts"] and e.result["counts"]["heard"] == 1


# --- the sound of a take, edited by hand ------------------------------------------------------------------------


def test_only_sound_edits_that_mean_something_are_kept():
    line = {
        "audio": {
            "head": "0.25",
            "tail": 0,
            "speed": 1,
            "fade_out": 0.2,
            "fade_in": 9,
            "cuts": [[2.0, 2.5], [1.0, 1.2], [2.4, 3.0], [5, 4], ["x", 1], [-1, 2]],
            "mutes": [],
            "junk": 1,
        }
    }
    got = clean_edits({"lines": {"L001": line, "L002": {"audio": {"speed": 1, "head": 0}}, "L003": {"audio": "x"}}})
    assert got["lines"] == {"L001": {"audio": {"head": 0.25, "fade_out": 0.2, "cuts": [[1.0, 1.2], [2.0, 3.0]]}}}
    added = {"N001": {"start": 1, "end": 3, "text": "да", "audio": {"speed": 1.2}}}
    assert clean_edits({"added": added})["added"]["N001"]["audio"] == {"speed": 1.2}


def test_a_take_is_cut_silenced_and_slowed_by_hand(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soxr")
    place = gpu_script("dub_place", monkeypatch)
    sr = 24000
    t = np.arange(4 * sr) / sr
    take = (0.3 * np.sin(2 * np.pi * (200 + 100 * np.floor(t)) * t)).astype(
        np.float32
    )  # 200, 300, 400, 500 Hz a second

    def hz(y, a, b):  # the loudest frequency of y between a and b seconds
        piece = y[int(a * sr) : int(b * sr)]
        return abs(np.fft.rfftfreq(len(piece), 1 / sr)[np.argmax(np.abs(np.fft.rfft(piece)))])

    whole, note = place.place(take, sr, sr, 10, 0)
    assert len(whole) == pytest.approx(4 * sr, abs=sr * 0.05) and "take" not in note  # the clip is the take itself

    # the first half second and the last second go, and the third second is taken out: 1.5 s are left
    shape = {"head": 0.5, "tail": 1.0, "cuts": [[2.0, 3.0]]}
    cut, note = place.place(take, sr, sr, 10, 0, shape=shape)
    assert len(cut) / sr == pytest.approx(1.5, abs=0.05) and note["speed"] == 1.0 and note["cut_s"] == 0
    assert hz(cut, 0.05, 0.45) == pytest.approx(200, abs=5) and hz(cut, 0.55, 1.45) == pytest.approx(300, abs=5)
    assert note["take"]["dur"] == pytest.approx(4.0, abs=0.05) and len(note["take"]["peaks"]) > 150  # for the editor
    assert float(np.abs(np.diff(cut)).max()) < 0.2  # the pieces are joined without a click

    # a piece silenced stays in time; a fade at the end
    quiet, note = place.place(take, sr, sr, 10, 0, shape={"mutes": [[1.0, 2.0]], "fade_out": 0.5})
    assert len(quiet) == len(whole) and float(np.abs(quiet[int(1.1 * sr) : int(1.9 * sr)]).max()) == 0
    assert (
        float(np.abs(quiet[-int(0.05 * sr) :]).max()) < 0.05 < float(np.abs(quiet[int(3.2 * sr) : int(3.4 * sr)]).max())
    )

    # nearly everything cut: the take is left whole, and the note says so
    same, note = place.place(take, sr, sr, 10, 0, shape={"head": 3.0, "tail": 0.95})
    assert len(same) == len(whole) and note["edit_ignored"]
    assert place.spans([[3, 9], [1, 2], [1.5, 2.5], [5, 4]], 6) == [[1.0, 2.5], [3.0, 6.0]]


def test_a_tempo_set_by_hand_replaces_the_fit_to_the_window(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soxr")
    place = gpu_script("dub_place", monkeypatch)
    if not Path(place.FF).exists():
        pytest.skip("no ffmpeg of the GPU host here (the tempo is ffmpeg's atempo)")
    sr = 24000
    take = (0.3 * np.sin(2 * np.pi * 220 * np.arange(2 * sr) / sr)).astype(np.float32)
    slow, note = place.place(take, sr, sr, 10, 0, shape={"speed": 0.8})
    assert (
        len(slow) / sr == pytest.approx(2.5, abs=0.1)
        and note["speed"] == 0.8
        and note["take"]["dur"] == pytest.approx(2.0, abs=0.05)
    )


# --- the voice model kept in memory between requests (gpu/scripts/dub_voice_server.py) ---------------------------


def kept_pids(bench):
    """The keeping processes started on this host, by what each wrote when it began to listen."""
    import re

    logs = [f for f in (bench / "voice.log", bench / "run/voice.log") if f.exists()]
    return [int(n) for f in logs for n in re.findall(r"process (\d+) is listening", f.read_text())]


def gone(pid, wait=5.0):
    import os
    import time

    until = time.monotonic() + wait
    while time.monotonic() < until:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def kept():
    """A host with the process that keeps the voice model, and a stand-in for the voicing script that counts how
    often its "model" was made. Under /tmp: a socket's path is at most ~100 characters."""
    import contextlib
    import os
    import shutil
    import signal
    import sys
    import tempfile

    scripts = Path(__file__).resolve().parents[2] / "gpu/scripts"
    if not scripts.is_dir():
        pytest.skip("gpu/scripts is not in this checkout (backend-only image)")
    bench = Path(tempfile.mkdtemp(prefix="kv", dir="/tmp"))
    mine = bench / "scripts"
    mine.mkdir()
    for name in ("dub_voice_server.py", "dub_warm.py"):
        shutil.copy(scripts / name, mine / name)
    (mine / "dub_helper.py").write_text('WORD = "one"\n')
    (mine / "dub_episode_tts.py").write_text(
        "import os, subprocess, sys\n"
        "import dub_helper, dub_warm\n"
        "made = dub_warm.keep('model', lambda: [])\n"
        "made.append(1)\n"
        "print('run', len(made), dub_helper.WORD, os.environ.get('ASKED'), os.getcwd(), sys.argv[1:], flush=True)\n"
        "subprocess.run(['echo', 'from a program it started'])\n"
        "if 'three' in sys.argv: sys.exit(3)\n"
        "if 'fail' in sys.argv: raise SystemExit('it failed')\n"
    )
    for env in ("omnivoice", "hf5"):
        (bench / f"envs/{env}/bin").mkdir(parents=True)
        (bench / f"envs/{env}/bin/python").symlink_to(sys.executable)
    try:
        yield bench, mine
    finally:
        for pid in kept_pids(bench):  # none is left running by a test that failed half-way
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
        shutil.rmtree(bench, ignore_errors=True)


def kept_ask(sock, request):
    import socket

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(20)
        c.connect(str(sock))
        c.sendall((json.dumps(request) + "\n").encode())
        return [json.loads(line) for line in c.makefile("r").read().splitlines()]


def test_the_kept_process_runs_a_script_again_with_what_it_kept(kept):
    """One process, the script run in it again and again: what the script keeps is made once, its helpers are read
    from disk every time, each run has its own arguments, folder, environment and log, and its exit code comes back."""
    import os
    import signal
    import subprocess
    import sys
    import time

    bench, scripts = kept
    sock, log = bench / "run/voice.sock", bench / "out.log"
    with open(bench / "voice.log", "w") as f:
        subprocess.run(
            [sys.executable, str(scripts / "dub_voice_server.py"), str(sock)],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=30,
        )  # it leaves its starter at once
    for _ in range(100):
        if sock.exists():
            break
        time.sleep(0.05)
    pid = kept_ask(sock, {"ping": True})[0]["pid"]
    assert pid != os.getpid() and kept_pids(bench) == [pid]
    script = str(scripts / "dub_episode_tts.py")
    request = {"argv": [script, "a", "--only", "L001"], "log": str(log), "cwd": str(bench), "env": {"ASKED": "yes"}}
    assert kept_ask(sock, request) == [{"pid": pid}, {"code": 0}]
    (scripts / "dub_helper.py").write_text('WORD = "two"\n')  # a `git pull` between two requests
    assert kept_ask(sock, {**request, "env": {}})[-1] == {"code": 0}
    assert kept_ask(sock, {**request, "argv": [script, "three"]})[-1] == {"code": 3}
    assert kept_ask(sock, {**request, "argv": [script, "fail"]})[-1] == {"code": 1}
    said = log.read_text().splitlines()
    runs = [line for line in said if line.startswith("run ")]
    assert runs[0] == f"run 1 one yes {bench.resolve()} ['a', '--only', 'L001']"
    assert runs[1] == f"run 2 two None {bench.resolve()} ['a', '--only', 'L001']"  # kept; the helper read again
    assert [r.split()[1] for r in runs] == ["1", "2", "3", "4"]
    assert said.count("from a program it started") == 4 and "it failed" in said
    assert "kept: model" in (bench / "voice.log").read_text()
    os.kill(pid, signal.SIGTERM)
    assert gone(pid)
    with pytest.raises(OSError):
        kept_ask(sock, {"ping": True})


def test_a_run_that_fails_in_the_kept_process_is_run_by_itself(kept, done_job):
    """Whatever goes wrong in the process that keeps the model, a line is voiced as it was before a model was kept:
    the script runs once more by itself, and the process goes - what it kept may be why."""
    bench, scripts = kept
    (scripts / "dub_episode_tts.py").write_text(
        "import sys\n"
        "import dub_warm\n"
        "print('kept' if dub_warm.KEPT is not None else 'alone', sys.argv[-1], flush=True)\n"
        "if dub_warm.KEPT is not None and sys.argv[-1] == 'L002': sys.exit(4)\n"
        "if sys.argv[-1] == 'L003': sys.exit(5)\n"
    )
    e = Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)
    with (
        override_settings(DUBBING_BENCH_DIR=str(bench), DUBBING_SCRIPTS_DIR=str(scripts), DUBBING_KEEP_VOICE=True),
        mock.patch("dubbing.editing.notify_editor"),
    ):
        s = editing.Session(e)
        s.DUB.mkdir(parents=True)
        s.r.LOGS.mkdir(parents=True)
        s.mix = lambda *more: None

        def ran():
            return [line for line in s.logfile.read_text().splitlines() if line.startswith(("kept ", "alone "))]

        s.voice(["L001"])
        first = s.kept_ping()
        assert first and ran() == ["kept L001"]
        s.voice(["L002"])  # fails in the keeping process only: voiced all the same
        assert ran() == ["kept L001", "kept L002", "alone L002"]
        assert gone(first) and s.kept_ping() is None
        with pytest.raises(editing.StepError, match="exit code 5"):  # fails either way: the script's own error
            s.voice(["L003"])
        assert ran()[-2:] == ["kept L003", "alone L003"]
        assert all(gone(pid) for pid in kept_pids(bench)) and s.kept_ping() is None


def test_a_line_is_voiced_in_the_kept_process_and_the_process_gives_way(kept, done_job):
    """The editor's worker starts the keeping process with the first line voiced, uses it for the next ones, counts
    its memory in the GPU's ledger - and it leaves when somebody needs that memory and nobody is using it."""
    import os

    from dubbing import resources

    bench, scripts = kept
    e = Editor.objects.create(job=done_job, lang="ru", state=Editor.State.READY)
    with (
        override_settings(DUBBING_BENCH_DIR=str(bench), DUBBING_SCRIPTS_DIR=str(scripts), DUBBING_KEEP_VOICE=True),
        mock.patch("dubbing.editing.notify_editor"),
    ):
        s = editing.Session(e)
        s.DUB.mkdir(parents=True)
        s.r.LOGS.mkdir(parents=True)
        s.mix = lambda *more: None
        plain = []
        real_sh = s.sh
        s.sh = lambda cmd, env=None: plain.append([str(c) for c in cmd]) or real_sh(cmd, env)

        s.voice(["L001"])
        pid = s.kept_ping()
        assert pid and pid != os.getpid() and not plain  # nothing was run by itself
        s.voice(["L002", "L003"])
        said = [line for line in s.logfile.read_text().splitlines() if line.startswith(("run ", "$ "))]
        assert said[0].startswith("$ ") and said[0].endswith("--only L001") and said[1].startswith("run 1 one")
        assert said[3].startswith("run 2 one") and said[3].endswith("'--only', 'L002,L003']")  # the model: made once
        held = resources.holders("gpu")
        assert [(h["owner"], h["amount"], h["pid"], h["evictable"]) for h in held] == [
            ("editor/voice model", editing.KEPT_GPU_GB, pid, True)
        ]  # the request's own part is given back; what the process keeps stays counted

        # a request in the middle of its run: the process is not asked to leave
        assert resources.try_acquire("gpu", 1, "editor/x/ru", uses=pid) and not resources.evict("gpu", wait=0.5)
        resources.release("gpu", "editor/x/ru")
        assert s.kept_ping() == pid

        # a job's step needs more than is left: the kept model gives way
        resources.acquire("gpu", 38, "job/step")
        assert gone(pid) and s.kept_ping() is None
        assert [h["owner"] for h in resources.holders("gpu")] == ["job/step"]

        # no room in the budget to keep a model: none is kept (the request then waits for its part like any other)
        assert s.kept_voice(s.py("omnivoice")) is None
        assert all(gone(p) for p in kept_pids(bench)) and s.kept_ping() is None
        resources.release("gpu", "job/step")

        # the keeping process cannot be had (its script is missing here): the script runs by itself, as before
        (scripts / "dub_voice_server.py").rename(scripts / "away.py")
        s.voice(["L004"])
        assert len(plain) == 1 and plain[0][-1] == "L004" and s.kept_ping() is None
        assert s.logfile.read_text().splitlines()[-2].startswith("run 1 one")  # a model of its own, made and gone
        (scripts / "away.py").rename(scripts / "dub_voice_server.py")

        # the worker is stopped in the middle of a run: the run does not go on without its request
        (scripts / "dub_episode_tts.py").write_text("import time\nprint('long', flush=True)\ntime.sleep(60)\n")
        s.say = lambda text: setattr(s, "stopping", "long" in text)
        with pytest.raises(editing.WorkerStopping):
            s.voice(["L005"])
        assert all(gone(p) for p in kept_pids(bench)) and s.kept_ping() is None
