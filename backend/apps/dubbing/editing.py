"""The editor of a finished dub (the page studio/<job>/editor/<lang>/): what a person asks the GPU host to do.

A request is one of
  prepare  make the editor's files for this language (the stems as the browser plays them, every dubbed line as it
           sits in the mix, the state: lines, characters, takes, voice samples)
  voice    voice these lines again with the changes laid over them (other words, another character, another sample)
  place    put these lines in the mix again (moved, louder, quieter)
  take     a line goes back to one of its earlier takes
  redo     the studio's own steps again for a part of the episode - a stretch marked on the timeline or the lines
           named: `hear` (recognise the speech of the stretch again: the lines that stand there get the words heard
           now, and what is said where no line stood becomes new lines; lines named are heard by themselves and
           nothing is added), `who` (who says each line is decided again from the script, by the LLM; asked by
           itself for the lines `hear` added), `translate`, `voice`.
           Any of them, in that order. What a step finds becomes a change of the person's edits, laid over the edits
           as they are by then (the person may have gone on working), and the page takes it as one more change
  build    mix everything again and replace the job's video, audio and subtitles of this language

Requests of one editor wait in Editor.queue and run one after another on the GPU host: a Celery task each, on the
queue DUBBING_EDIT_QUEUE, served by a worker of its own (scripts/gpu_worker.sh edit) so that a line voiced again does
not wait behind a whole episode. What they use of the host - GPU memory, a CPU slot - goes through the same ledger as
the jobs (resources.py). The scripts are the pipeline's own (gpu/scripts: the recognition of the job's language,
dub_translate_scene.py --only, dub_episode_tts.py --only, dub_mix.py --editor) with dub_who.py, dub_redo.py and
dub_editor.py around them; their output goes to <job>/logs/editor_<lang>.log and its last lines to the page.

The files are made in <job>/dub/editor/ on the host and sent to the storage under dubbing/<job uid>/editor/. Every
file but state.json has a name that never means two things (a counter or a checksum), so it is sent once.
"""

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import uuid

from django.conf import settings
from django.core.files import File
from django.core.files.storage import default_storage
from django.db import transaction
from django.utils import timezone

import structlog
from celery import shared_task

from . import resources, usage
from .models import Editor, Job, LLMUsage
from .realtime import notify, notify_editor
from .runner import LLM_MODEL, Runner, StepError, WorkerStopping, db, llm_up
from .serializers import clean_edits

log = structlog.get_logger(__name__)

ACTIONS = ("prepare", "voice", "place", "take", "redo", "build")
REDO = ("hear", "who", "translate", "voice")  # the steps of a `redo` request, in the order they run
EDIT_TIME_LIMIT = 6 * 60 * 60  # a whole long episode voiced again; a request is minutes as a rule
VOICE_GPU_GB = 10  # as the job's voicing step (runner.NEEDS)
# Of them the process that keeps the voice model loaded between requests holds this much all the time (2026-12-28:
# 4.3 GB with OmniVoice and Whisper in it, a line being voiced; Ovoz for Uzbek is 3.4 GB of its own)
KEPT_GPU_GB = 6
KEPT_OWNER = "editor/voice model"
HEAR_GPU_GB = 8  # as the job's recognition step
HEAR_MAX_S = 600  # the longest stretch (or lines together) recognised again at once: an episode is a job, not an edit
MAX_LINES = 2000  # lines in one request


def merge_edits(edits: dict, delta: dict) -> dict:
    """The edits with a change laid over them (gpu/scripts/dub_redo.py): {"lines": {id: {key: value | None}},
    "added": {id: {...} | None}} - None takes a key, or an added line, away. Neither argument is changed."""
    out = {k: dict((edits or {}).get(k) or {}) for k in ("lines", "added", "characters", "roles")}
    for section in ("lines", "added"):
        for i, change in (delta.get(section) or {}).items():
            if change is None:
                out[section].pop(i, None)
                continue
            line = {**(out[section].get(i) or {}), **change}
            out[section][i] = {k: v for k, v in line.items() if v is not None}
    return out


def ask(editor: Editor, action: str, **what) -> Editor:
    """Put a request in the editor's queue and wake the GPU host (when the surrounding transaction commits)."""
    item = {"id": uuid.uuid4().hex[:12], "action": action, "asked": timezone.now().isoformat(), **what}
    with transaction.atomic():
        e = Editor.objects.select_for_update().get(pk=editor.pk)
        e.queue = [*e.queue, item]
        e.error = ""
        if action == "prepare":
            e.state = Editor.State.PREPARING
        e.save(update_fields=["queue", "error", "state", "updated_at"])
        transaction.on_commit(lambda: (send(e.pk, item["id"]), notify_editor(e)))
    return e


def send(editor_id: int, item_id: str) -> None:
    run_edit.apply_async(args=[editor_id, item_id], queue=settings.DUBBING_EDIT_QUEUE)


@shared_task(name="dubbing.edit", time_limit=EDIT_TIME_LIMIT + 300, soft_time_limit=EDIT_TIME_LIMIT)
def run_edit(editor_id: int, item_id: str) -> str:
    """Runs on the GPU host (queue settings.DUBBING_EDIT_QUEUE, one request at a time)."""
    editor = Editor.objects.select_related("job").filter(pk=editor_id).first()
    if editor is None:
        return "deleted"
    session = Session(editor)

    def on_term(signum, frame):  # make gpu-restart: the script stops, the request waits for the next worker
        session.stopping = True

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        return session.run(item_id)
    finally:
        signal.signal(signal.SIGTERM, previous)


def requeue_waiting() -> int:
    """The edit worker starts: requests left in the queues by a restart are sent again (those marked running were
    cut off - they start over; the scripts keep what is done). Returns how many."""
    n = 0
    for e in Editor.objects.exclude(queue=[]):
        e.queue = [{k: v for k, v in q.items() if k != "running"} for q in e.queue]
        e.save(update_fields=["queue", "updated_at"])
        for q in e.queue:
            send(e.pk, q["id"])
            n += 1
    return n


def storage_url(name: str) -> str:
    return default_storage.url(name)


def delete_files(job: Job) -> None:
    """Remove a job's editor files from the storage (the job is being deleted)."""
    prefix = f"dubbing/{job.uid}/editor"

    def walk(path):
        try:
            dirs, files = default_storage.listdir(path)
        except (FileNotFoundError, NotADirectoryError, OSError):
            return
        for f in files:
            default_storage.delete(f"{path}/{f}")
        for d in dirs:
            walk(f"{path}/{d}")

    walk(prefix)


class Session:
    """One request of an editor, run on the GPU host."""

    def __init__(self, editor: Editor):
        self.e = editor
        self.job = editor.job
        self.lang = editor.lang
        self.r = Runner(self.job)  # the job's folders, environments and media on the host
        self.DUB, self.S = self.r.DUB, self.r.S
        self.ED = self.DUB / "editor"
        self.logfile = self.r.LOGS / f"editor_{self.lang}.log"
        self.edits = self.DUB / f"edits_{self.lang}.json"
        self.translations = self.DUB / f"translate_glm_{self.lang}_log.json"
        self.revision = editor.revision
        self.result = None  # what a `redo` request did, for the page
        self.heard = []  # the lines a `hear` step added
        self.told = 0.0
        self.stopping = False  # the worker is being stopped: the request stays in the queue for the next one

    # ------------------------------------------------------------------ the queue
    def claim(self, item_id: str) -> dict | None:
        """Mark the request as running. A voicing request takes the other waiting voicing requests with it: the model
        is loaded once for all their lines. None: the request is gone (another one took it)."""
        with transaction.atomic():
            e = Editor.objects.select_for_update().select_related("job").get(pk=self.e.pk)
            item = next((q for q in e.queue if q["id"] == item_id), None)
            if item is None:
                return None
            if item["action"] in ("voice", "place"):
                more = [
                    q for q in e.queue if q["action"] == item["action"] and q["id"] != item_id and not q.get("running")
                ]
                lines = list(dict.fromkeys([*item.get("lines", []), *(i for q in more for i in q.get("lines", []))]))
                item = {**item, "lines": lines}
                gone = {q["id"] for q in more}
                e.queue = [q for q in e.queue if q["id"] not in gone]
            item = {**item, "running": True, "started": timezone.now().isoformat()}
            e.queue = [item if q["id"] == item_id else q for q in e.queue]
            e.progress = ""
            e.save(update_fields=["queue", "progress", "updated_at"])
        self.e = e
        return item

    def run(self, item_id: str) -> str:
        item = db(self.claim, item_id)
        if item is None:
            return "gone"
        notify_editor(self.e)
        error = ""
        try:
            if self.job.state != Job.State.DONE:
                raise StepError("the job is not finished")
            self.r.LOGS.mkdir(parents=True, exist_ok=True)
            getattr(self, f"do_{item['action']}")(item)
        except Exception as exc:
            error = str(exc).strip()[-1500:] or type(exc).__name__
            log.warning(
                "dubbing_edit_failed", job=str(self.job.uid), lang=self.lang, action=item["action"], error=error
            )
        db(self.finish, item, error)
        notify_editor(self.e)
        if item["action"] == "build" and not error:
            notify(self.job)  # the studio page: the job has a new video
        return "failed" if error else "done"

    def finish(self, item: dict, error: str) -> None:
        with transaction.atomic():
            e = Editor.objects.select_for_update().select_related("job").get(pk=self.e.pk)
            e.queue = [q for q in e.queue if q["id"] != item["id"]]
            e.error, e.progress = error, ""
            if self.result is not None:
                e.result = {**self.result, "error": bool(error), "at": timezone.now().isoformat()}
            if item["action"] == "prepare":
                e.state = Editor.State.FAILED if error else Editor.State.READY
            if not error:
                e.version += 1
                if item["action"] == "build":
                    e.dirty = e.revision != self.revision  # changed while the video was being built: still owed
                elif item["action"] != "prepare":
                    e.dirty = True
            e.save(update_fields=["queue", "error", "progress", "result", "state", "version", "dirty", "updated_at"])
        self.e = e

    # ------------------------------------------------------------------ helpers
    def say(self, text: str) -> None:
        """A line for the page (at most every 2 s: the page is told, not flooded)."""
        if time.monotonic() - self.told < 2:
            return
        self.told = time.monotonic()
        db(Editor.objects.filter(pk=self.e.pk).update, progress=text[-1500:], updated_at=timezone.now())
        notify_editor(self.e)

    def write_edits(self) -> None:
        """The person's changes as the scripts read them; which revision they are is remembered for `build`."""
        e = db(Editor.objects.get, pk=self.e.pk)
        self.revision = e.revision
        self.edits.write_text(json.dumps(e.edits or {}, ensure_ascii=False))

    def sh(self, cmd, env=None) -> None:
        """One script on the host: its output to the editor's log, the last lines to the page."""
        with open(self.logfile, "a") as f:
            f.write(f"\n$ {' '.join(map(str, cmd))}\n")
            f.flush()
            p = subprocess.Popen(
                [str(c) for c in cmd],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=str(self.r.B),
                env=self.r.environ(extra=env),
                start_new_session=True,
            )
            told = time.monotonic()
            while p.poll() is None:
                time.sleep(0.2)  # a line voiced again is seconds of work: not a second more for noticing its end
                if self.stopping:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGTERM)
                    raise WorkerStopping
                if time.monotonic() - told >= 1:
                    told = time.monotonic()
                    self.say(self.tail(6))
        if p.returncode != 0:
            raise StepError(f"exit code {p.returncode}\n{self.tail(25)}")

    def tail(self, n: int) -> str:
        if not self.logfile.exists():
            return ""
        return "\n".join(self.logfile.read_text(errors="replace").splitlines()[-n:])

    @contextlib.contextmanager
    def holding(self, kind: str, amount: float, uses: int | None = None):
        """A part of the host (GPU memory in GB, a CPU slot), shared with the jobs; the page says what it waits for.
        uses: the process with the kept voice model this request works through."""
        owner = f"editor/{self.job.uid.hex[:8]}/{self.lang}"
        resources.acquire(kind, amount, owner, on_wait=self.say, uses=uses)
        try:
            yield
        finally:
            resources.release(kind, owner)

    def py(self, env: str) -> str:
        return self.r.py(env)

    def mix(self, *more) -> None:
        self.sh(
            [
                self.py("dub"),
                self.S / "dub_mix.py",
                self.DUB,
                self.lang,
                self.r.media(),
                "--name",
                self.r.safe_name(),
                "--translations",
                self.translations,
                "--edits",
                self.edits,
                "--editor",
                *more,
            ]
        )

    def state(self, action: str = "state") -> None:
        self.sh([self.py("dub"), self.S / "dub_editor.py", action, self.DUB, self.lang, "--edits", self.edits])

    def upload(self) -> int:
        """Send the editor's files the storage does not have yet (state.json always: it is the one that changes).
        Returns how many were sent."""
        self.ED.mkdir(parents=True, exist_ok=True)
        index = self.ED / ".sent.json"
        sent = set(json.loads(index.read_text())) if index.exists() else set()
        n = 0
        for path in sorted(self.ED.rglob("*")):
            rel = path.relative_to(self.ED).as_posix()
            if not path.is_file() or path.name.startswith(".") or ".part." in path.name or path.name == "placed.json":
                continue
            fresh = path.name == "state.json"
            if rel in sent and not fresh:
                continue
            key = f"{self.e.prefix}{rel}"
            if default_storage.exists(key):  # the storage keeps one file under a name: replace it
                default_storage.delete(key)
            with open(path, "rb") as f:
                default_storage.save(key, File(f))
            if not fresh:
                sent.add(rel)
            n += 1
        index.write_text(json.dumps(sorted(sent)))
        return n

    # ------------------------------------------------------------------ the requests
    def do_prepare(self, item: dict) -> None:
        self.write_edits()
        with self.holding("cpu", 1):
            self.mix("--no-outputs")
            self.state("prepare")
        self.upload()

    def do_voice(self, item: dict) -> None:
        lines = [str(i) for i in item.get("lines", [])][:MAX_LINES]
        if not lines:
            return
        self.write_edits()
        self.voice(lines)
        self.state()
        self.upload()

    def voice(self, lines: list[str]) -> None:
        """Voice these lines again as the edits have them, and put them in the mix. The script runs in the process
        that keeps the voice model loaded when there is one (or one can be started), else by itself."""
        cmd = [
            self.py("omnivoice"),
            self.S / "dub_episode_tts.py",
            self.DUB,
            self.lang,
            "--translations",
            self.translations,
            "--check-python",
            self.py("hf4" if self.lang in ("ky", "tg", "tk") else "hf5"),
            "--edits",
            self.edits,
            "--only",
            ",".join(lines),
        ]
        kept, done = self.kept_voice(cmd[0]) if settings.DUBBING_KEEP_VOICE else None, False
        if kept:
            with self.holding("gpu", VOICE_GPU_GB - KEPT_GPU_GB, uses=kept):
                done = self.ask_kept(cmd, kept)
        if not done:
            with self.holding("gpu", VOICE_GPU_GB):
                self.sh(cmd)
        self.mix("--only", ",".join(lines))

    # The voice model kept in memory (gpu/scripts/dub_voice_server.py). 2026-12-28: one line voiced again took 17 s in
    # the script, 2 s of them the line itself; with the model kept and only the asked lines prepared it is 3-4 s.
    @property
    def kept_socket(self):
        return self.r.B / "run" / "voice.sock"

    def kept_ping(self) -> int | bool | None:
        """The pid of the process that keeps the voice model; None: nothing listens; False: it does not answer (it
        is in the middle of another run)."""
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.settimeout(5)
                c.connect(str(self.kept_socket))
                c.sendall(b'{"ping": true}\n')
                return int(json.loads(c.makefile("r").readline())["pid"])
        except (FileNotFoundError, ConnectionRefusedError):
            return None
        except (OSError, ValueError, KeyError):
            return False

    def kept_voice(self, python) -> int | None:
        """The process that keeps the voice model: its pid - started when none listens - or None when it cannot be
        had: it does not start, it is busy, or the GPU's budget has no room to keep a model in (the script then
        runs by itself and takes what it needs for as long as it runs)."""
        pid = self.kept_ping()
        if pid is None:
            self.kept_socket.parent.mkdir(parents=True, exist_ok=True)
            idle = str(settings.DUBBING_KEEP_VOICE_IDLE_MIN)
            start = [str(python), str(self.S / "dub_voice_server.py"), str(self.kept_socket), "--idle-min", idle]
            try:
                with open(self.kept_socket.with_name("voice.log"), "a") as f:  # it leaves its starter at once
                    subprocess.run(
                        start,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=str(self.r.B),
                        env=self.r.environ(),
                        start_new_session=True,
                        timeout=60,
                        check=True,
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                log.warning("dubbing_kept_voice_not_started", error=str(exc)[:300])
                return None
            for _ in range(100):  # it listens before it loads anything
                pid = self.kept_ping()
                if pid:
                    break
                time.sleep(0.1)
        if not pid:
            return None
        if not resources.hold("gpu", KEPT_GPU_GB, KEPT_OWNER, pid, evictable=True):
            self.stop_kept(pid)  # jobs hold the budget: no model is kept now
            return None
        return pid

    @staticmethod
    def stop_kept(pid: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGTERM)  # with what it started (the hearing check of Uzbek)

    def ask_kept(self, cmd, pid: int) -> bool:
        """Run a script in the process that keeps the voice model, its output in the editor's log as from sh().
        False: it was gone before it took the request, or the run failed in it (the caller runs the script by
        itself)."""
        mine = {k: v for k, v in self.r.environ().items() if os.environ.get(k) != v}
        request = {"argv": [str(c) for c in cmd[1:]], "log": str(self.logfile), "cwd": str(self.r.B), "env": mine}
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(5)
            conn.connect(str(self.kept_socket))
            with open(self.logfile, "a") as f:
                f.write(f"\n$ {' '.join(map(str, cmd))}\n")
            conn.sendall((json.dumps(request) + "\n").encode())
        except OSError:
            conn.close()
            return False
        got, buf, told = {}, b"", time.monotonic()
        try:
            conn.settimeout(0.2)
            while "code" not in got:  # {"pid": ...} at once, {"code": ...} when the script has ended
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    chunk = None
                if chunk == b"":
                    break  # it stopped in the middle
                if chunk:
                    *whole, buf = (buf + chunk).split(b"\n")
                    for line in whole:
                        got.update(json.loads(line))
                if self.stopping:
                    raise WorkerStopping
                if time.monotonic() - told >= 1:
                    told = time.monotonic()
                    self.say(self.tail(6))
        except BaseException:  # the worker is stopped, the time is up: the run does not go on without its request
            self.stop_kept(pid)
            raise
        finally:
            conn.close()
        if got.get("code") != 0:
            # It ran and failed, or stopped in the middle. What it kept may be why, so the process goes and the caller
            # runs the script by itself: with a model kept a line is never worse off than it was without one. A script
            # that fails for a reason of its own fails there again, and that is the error the page shows.
            what = f"exit code {got['code']}" if "code" in got else "it stopped before the script ended"
            log.warning("dubbing_kept_voice_failed", what=what, said=self.tail(6)[-600:])
            self.stop_kept(pid)
            with open(self.logfile, "a") as f:
                f.write(f"\n(the process that keeps the voice model: {what}; the script now runs by itself)\n")
            return False
        return True

    def do_place(self, item: dict) -> None:
        lines = [str(i) for i in item.get("lines", [])][:MAX_LINES]
        if not lines:
            return
        self.write_edits()
        self.mix("--only", ",".join(lines))
        self.state()
        self.upload()

    def do_take(self, item: dict) -> None:
        line, n = str(item["line"]), int(item["n"])
        self.write_edits()
        self.sh([self.py("dub"), self.S / "dub_editor.py", "take", self.DUB, self.lang, line, n])
        self.mix("--only", line)
        self.state()
        self.upload()

    def do_build(self, item: dict) -> None:
        self.write_edits()
        with self.holding("cpu", 1):
            self.mix()
            self.sh(
                [
                    self.py("dub"),
                    self.S / "dub_episode_page.py",
                    self.DUB,
                    f"glm_{self.lang}",
                    self.lang,
                    self.edits,
                ]
            )
            self.state()
        self.say("sending the video")
        db(self.r.publish_outputs, self.lang)
        self.r.measure()
        self.upload()

    # ------------------------------------------------------------------ the studio's steps again, for a part
    def do_redo(self, item: dict) -> None:
        steps = [name for name in REDO if name in (item.get("steps") or [])]
        if item.get("lines"):
            part = ["--lines", ",".join(str(i) for i in item["lines"][:MAX_LINES])]
        else:
            part = ["--start", item["start"], "--end", item["end"]]
        work = self.DUB / "redo" / f"{self.lang}_{item['id']}"
        self.result = {"id": item["id"], "action": "redo", "steps": steps, "counts": {}}
        self.write_edits()
        try:
            for name in steps:
                self.result["counts"].update(getattr(self, f"redo_{name}")(work, part) or {})
                if name == "hear" and self.heard and "who" not in steps:
                    # words where no line stood: who says the new lines is asked at once (until then they are his
                    # who speaks next to them). Best effort: without the LLM the lines stay as they are
                    with contextlib.suppress(StepError):
                        self.result["counts"].update(self.redo_who(work, ["--lines", ",".join(self.heard)]))
        finally:
            shutil.rmtree(work, ignore_errors=True)
        self.state()
        self.upload()

    def redo(self, action: str, work, *more) -> None:
        cmd = [self.py("dub"), self.S / "dub_redo.py", action, self.DUB, self.lang, work]
        self.sh([*cmd, "--edits", self.edits, "--translations", self.translations, "--src", self.r.src, *more])

    def merge(self, work) -> dict:
        """Lay what a step found over the person's edits as they are now -> what it counted."""
        delta = json.loads((work / "delta.json").read_text())
        counts = delta.pop("counts", {})
        if not (delta.get("lines") or delta.get("added")):
            return counts

        def save():
            with transaction.atomic():
                e = Editor.objects.select_for_update().select_related("job").get(pk=self.e.pk)
                e.edits = clean_edits(merge_edits(e.edits, delta))
                e.revision += 1
                e.dirty = True
                e.save(update_fields=["edits", "revision", "dirty", "updated_at"])
            return e

        self.e = db(save)
        notify_editor(self.e)  # the page shows the change at once, the steps after it go on
        self.write_edits()
        return counts

    def recognise(self, work) -> None:
        """The job's own recognition on the stretch cut into <work> (as runner.st_stt runs it on the whole video)."""
        r, env = self.r, None
        if r.src == "uz":
            cmd = [self.py("hf5"), self.S / "asr_words.py", "--asr", "ovoz", "--items", work]
        elif r.asr == "cohere":
            cmd = [self.py("cohere"), self.S / "asr_words_cohere.py", work, "--lang", r.src]
        else:
            env = r.fw_env() if r.src == "ar" else None
            cmd = [self.py("fw" if r.src == "ar" else "qwenasr"), self.S / "asr_words_intl.py", work]
            cmd += ["--lang", r.src, "--name", r.asr]
        with self.holding("gpu", HEAR_GPU_GB):
            self.sh(cmd, env=env)

    def redo_hear(self, work, part) -> dict:
        """The speech of the stretch (or of the lines named), recognised again: on the sound of the video as the
        job did it, and on the voice stem (no music, no effects) when nothing is heard there."""
        sounds = [p for p in (self.r.C / "audio_16k.wav", self.DUB / "stems/vocals_16k.wav") if p.exists()]
        if not sounds:
            raise StepError("the job's sound is not on the host any more")
        for sound in sounds:
            self.redo("cut", work, *part, "--audio", sound, "--most", HEAR_MAX_S)
            self.recognise(work)
            self.redo("heard", work, *part)
            if json.loads((work / "phrases.json").read_text())["phrases"]:
                break
        else:
            return {"heard": 0}
        self.redo("lines", work, *part)
        made = json.loads((work / "delta.json").read_text()).get("added") or {}
        self.heard = [i for i, line in made.items() if line and "start" in line]
        return self.merge(work)

    def redo_who(self, work, part) -> dict:
        """Who says the lines, decided again from the script by the LLM, as the cast step decides it (dub_who.py:
        by the voice alone it went wrong where it mattered, see there)."""
        if not llm_up():
            raise StepError("the LLM server does not answer: who speaks was not decided")
        cmd = [self.py("dub"), self.S / "dub_who.py", self.DUB, self.lang, work]
        self.sh([*cmd, "--edits", self.edits, "--src", self.r.src, *part], env={"GLM_WEIGHT": "1.000"})
        self.count_tokens(work / "who_log.json")
        return self.merge(work)

    def redo_translate(self, work, part) -> dict:
        self.redo("target", work, *part, "--for", "translate")
        ids = json.loads((work / "target.json").read_text())
        if not ids:
            return {"translated": 0}
        if not llm_up():
            raise StepError("the LLM server does not answer: nothing was translated")
        r, tag, slots = self.r, f"editor_{self.lang}", settings.DUBBING_LLM_SLOTS or 8
        cmd = [self.py("dub"), self.S / "dub_translate_scene.py", self.DUB, "--src", r.src, "--langs", self.lang]
        if r.spk_words.exists():
            cmd += ["--episode-script", r.spk_words]
        if (self.DUB / "roles.json").exists():
            cmd += ["--roles", self.DUB / "roles.json"]
        # the job's own way of translating (runner.st_translate), for these lines only and under a tag of its own
        cmd += ["--batch", "12", "--count", "none", "--fix", "versions", "--fix-effort", "low", "--fallback-at", "3"]
        cmd += ["--max-tokens", "0", "--tok-s", "37", "--workers", str(slots), "--tag", tag, "--approved"]
        cmd += ["--edits", self.edits, "--only", ",".join(ids)]
        self.sh(cmd, env={"GLM_WEIGHT": "1.000"})
        self.count_tokens(self.DUB / f"translate_{tag}_log.json")
        self.redo("texts", work, "--new", self.DUB / f"translations_{tag}.json")
        return self.merge(work)

    def count_tokens(self, log) -> None:
        """What the editor's LLM requests of this language cost (a script's log with its calls), added up over all
        of them (usage reports)."""
        spent = usage.from_translation(log)
        if not spent["requests"]:
            return

        def save():
            step = f"editor:{self.lang}"
            row = LLMUsage.objects.filter(job_uid=self.job.uid, step=step).first()
            total = {k: spent[k] + (getattr(row, k) if row else 0) for k in usage.FIELDS}
            usage.record(self.job, step, lang=self.lang, model=LLM_MODEL, **total)

        db(save)

    def redo_voice(self, work, part) -> dict:
        self.redo("target", work, *part, "--for", "voice")
        ids = json.loads((work / "target.json").read_text())
        if ids:
            self.voice(ids)
        return {"voiced": len(ids)}
