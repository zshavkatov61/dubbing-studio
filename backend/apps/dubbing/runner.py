"""Runs one dubbing job on the GPU host (called by the Celery task in the `gpu` queue).

Every step is a subprocess in its own model environment under DUBBING_BENCH_DIR (~/stt_bench/envs/<name>), running a
script from DUBBING_SCRIPTS_DIR (the repo's gpu/scripts). Work files live in <bench>/runs/studio_<uid>/ (the layout the
STT / diarization scripts expect).

Self-healing - a job finishes without anyone watching it:
- LLM (GLM) unreachable: the step does not fail; the job waits, probing the server every DUBBING_LLM_CHECK_S
  (a GET /models, no tokens), and re-runs the step when it answers - translation then redoes only the
  lines that failed (partial file). Gives up after DUBBING_LLM_MAX_WAIT_H, or if the LLM answers but lines keep
  failing for 3 rounds. A server that goes quiet while an LLM step's script runs is probed every LLM_PROBE_S: the
  page says so at once, and after DUBBING_LLM_STOP_MIN the script is stopped and the step waits the same way.
- GPU memory taken by another process: waits up to DUBBING_GPU_MAX_WAIT_MIN instead of failing.
- any other failure: the step is retried DUBBING_STEP_RETRIES times (pause 2, 4 min); bad input (no audio track,
  video too long, no source) fails at once (InputError) - retrying cannot fix it.
- heartbeat: the running step's updated_at moves every ~10 s (also while waiting); the watchdog (tasks.watchdog,
  Celery beat) puts a job back in the queue when the heartbeat stops (worker died, host rebooted);
- the database connection is re-opened when Postgres restarts under a long job;
- a step is skipped when its outputs exist, so a resumed job continues where it stopped;
- cancel: the API sets Job.cancel_requested; the runner polls it (also while waiting) and kills the step's process
  group;
- every change is pushed to the studio pages over WebSocket (realtime.notify);
- the GLM rules (<= 8 parallel requests per key across all runs, backoff) are enforced by gpu/scripts/glm_client.py.

Parallel work: the steps form a graph (deps) - independent steps run at the same time in threads (Demucs next to
speech recognition; a translated language is voiced and mixed while the next one translates); the GPU worker takes
several jobs at once. What they may use together - GPU memory, CPU slots - is a ledger shared by all jobs on the host
(resources.py, NEEDS); a step waiting for its turn says so on the page.
"""

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from pathlib import Path

from django.conf import settings
from django.core.files import File
from django.db import InterfaceError, OperationalError, connection
from django.utils import timezone

import structlog

from . import host, resources, usage
from .languages import asr_name
from .models import Job, JobOutput, JobStep
from .realtime import notify
from .steps import plan

log = structlog.get_logger(__name__)

VOICE_KW = '{"voice_smooth": false, "refine": false, "short_exclusive": false}'
YTDLP_FORMAT = (
    "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]/bv*+ba/b"
)


class StepError(Exception):
    """A step failed; retried DUBBING_STEP_RETRIES times."""


class InputError(StepError):
    """The input cannot be processed (no audio, too long, no source): fail at once, retrying cannot help."""


class LLMUnavailable(StepError):
    """The LLM did not answer (some lines untranslated, or the call failed): wait for it, then re-run the step.
    since: when it went quiet (HH:MM), if known."""

    def __init__(self, message="", since=None):
        super().__init__(message)
        self.since = since


class Cancelled(Exception):
    pass


class WorkerStopping(BaseException):
    """The GPU worker is being stopped (make gpu-restart, deploy): the step's processes are killed and the job goes
    back to the queue to continue under the next worker. BaseException so no retry handler swallows it."""


LLM_STEPS = ("cast", "translate")
LLM_MODEL = "GLM-5.3-Flash-NVFP4"
LLM_PROBE_S = 60  # while an LLM step's script runs: how often the runner asks whether the server answers at all


def db(fn, *args, **kwargs):
    """Run a DB call; if Postgres went away under a long job (restart, network), reconnect and retry."""
    for attempt in range(4):
        try:
            return fn(*args, **kwargs)
        except (OperationalError, InterfaceError):
            if attempt == 3:
                raise
            connection.close()
            time.sleep(5 * (attempt + 1))
    return None


def llm_url() -> str | None:
    f = Path(settings.DUBBING_LLM_URL_FILE).expanduser()
    return f.read_text().strip().rstrip("/") if f.exists() else None


def llm_key() -> str | None:
    """A key for the probe below: the worker's GLM_KEYS, else the key file next to the URL file. Never logged."""
    keys = [k.strip() for k in os.environ.get("GLM_KEYS", "").split(",") if k.strip()]
    f = Path(settings.DUBBING_LLM_URL_FILE).expanduser().with_name("llm_key")
    return keys[0] if keys else (f.read_text().strip() if f.exists() else None)


def llm_up() -> bool:
    """Does the LLM server answer at all? GET /models (no tokens): 2xx/4xx = up, no answer or 5xx = down.
    With the key, so a running step is not a 401 every minute in the server's log (2026-12-16: its firewall dropped
    everything from this host's address for an hour at a time while it answered other addresses; why is not known)."""
    url = llm_url()
    if not url:
        return True  # nothing to check against: let the step itself find out
    key = llm_key()
    req = urllib.request.Request(
        url + "/models", method="GET", headers={"Authorization": f"Bearer {key}"} if key else {}
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            return True
    except urllib.error.HTTPError as e:
        return e.code < 500
    except Exception:
        return False


def deps(key: str, keys: list[str]) -> list[str]:
    """Steps that must be done before `key` starts; independent branches run side by side:
    fetch -> separate (Demucs) -> stt (speech is also looked for on the voice stem: voices under loud music are missed
    on the mix) -> diarize -> cast (who says every phrase) -> lines; then per language translate -> tts -> mix, so a
    translated language is voiced and mixed while the next one translates."""
    name, _, lang = key.partition(":")
    return {
        "fetch": [],
        "separate": ["fetch"],
        "stt": ["fetch", "separate"],
        "diarize": ["stt"],
        "cast": ["diarize", "separate"],
        "lines": ["cast"],
        "translate": ["lines"],
        "tts": [f"translate:{lang}", "separate"],
        "mix": [f"tts:{lang}"],
        "report": [k for k in keys if k.startswith("mix:")],
    }[name]


# What a step holds on the host while it runs (resources.py), shared with the other jobs: GPU memory in GB, or a
# CPU slot. LLM steps hold nothing here - glm_client.py divides the keys' request slots between all runs.
NEEDS = {
    "fetch": None,
    "separate": ("gpu", 4),  # the track stays in RAM: models + one segment (1.6 GB peak, any length)
    "stt": ("gpu", 8),
    "diarize": ("gpu", 6),
    "lines": ("gpu", 4),
    "cast": None,
    "translate": None,
    "tts": ("gpu", 10),
    "mix": ("cpu", 1),
    "report": ("cpu", 1),
}


class _Inline:
    """Runs a submitted step at once in the calling thread (DUBBING_PARALLEL_STEPS=False: tests, debugging)."""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, fn, *args):
        f = Future()
        try:
            f.set_result(fn(*args))
        except BaseException as e:
            f.set_exception(e)
        return f

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def ensure_steps(job: Job) -> None:
    """Create the job's steps from the plan; keep the state of steps that already exist (resume)."""
    existing = {s.key: s for s in job.steps.all()}
    for order, (key, title) in enumerate(plan(job.src_lang, job.target_langs)):
        step = existing.get(key)
        if step is None:
            JobStep.objects.create(job=job, key=key, title=str(title), order=order)
        elif step.order != order:
            step.order = order
            step.save(update_fields=["order", "updated_at"])


class Runner:
    def __init__(self, job: Job):
        self.job = job
        self.procs = set()  # running step commands: several steps run side by side
        self.procs_lock = threading.Lock()
        self.stopping = threading.Event()  # the worker is being stopped: the job goes to the next worker
        self.banners = {}  # step pk -> a line shown above the step's log tail (the LLM server stopped answering)
        self.B = Path(settings.DUBBING_BENCH_DIR).expanduser()
        self.S = Path(settings.DUBBING_SCRIPTS_DIR).expanduser()
        self.J = self.B / "runs" / f"studio_{job.uid.hex[:12]}"
        self.C, self.DUB, self.LOGS = self.J / "content", self.J / "dub", self.J / "logs"
        self.src = job.src_lang
        self.set_asr()
        self.ff = str(self.B / "bin/ffmpeg")

    def set_asr(self):
        """The engine whose words the job uses (a job recognised before an engine change keeps its words)."""
        self.asr = asr_name(self.src, self.C)
        self.spk_words = self.J / f"diar_results/offline/3D-Speaker__campp__overlap1s/speaker_words_{self.asr}.json"

    # ------------------------------------------------------------------ helpers
    def py(self, env):
        return str(self.B / f"envs/{env}/bin/python")

    def media(self):
        files = [p for p in self.C.glob("source.*") if p.suffix not in (".json", ".part", ".ytdl")]
        return files[0] if files else None

    def cancel_requested(self) -> bool:
        return db(Job.objects.filter(pk=self.job.pk, cancel_requested=True).exists)

    def changed(self):
        notify(self.job)

    def note(self, step, text):
        """A status line shown on the page while the step waits (and a heartbeat for the watchdog)."""
        db(JobStep.objects.filter(pk=step.pk).update, log_tail=text, updated_at=timezone.now())
        self.changed()

    def wait(self, step, seconds, text):
        """Sleep without going silent: heartbeat + status every 10 s, cancel and worker stop honoured."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.note(step, text)
            if self.stopping.is_set():
                raise WorkerStopping
            if self.cancel_requested():
                raise Cancelled
            time.sleep(min(10, max(0.0, end - time.monotonic())))

    def wait_for_llm(self, step, deadline, since=None):
        since = since or timezone.localtime().strftime("%H:%M")
        while not llm_up():
            if time.monotonic() > deadline:
                raise StepError(f"the LLM server has not answered for {settings.DUBBING_LLM_MAX_WAIT_H:g} h")
            self.wait(
                step,
                settings.DUBBING_LLM_CHECK_S,
                f"LLM server unavailable since {since} - waiting, checking every {settings.DUBBING_LLM_CHECK_S} s; "
                "the step continues by itself when it answers",
            )

    def progress(self, key):
        name, _, lang = key.partition(":")
        man = self.DUB / "manifest.json"
        if name not in ("translate", "tts") or not man.exists():
            return None
        total = sum(not x.get("song") for x in json.loads(man.read_text())["lines"])  # songs are not dubbed
        if name == "translate":
            part = self.DUB / f"translate_glm_{lang}_partial.jsonl"
            done_ids = set()  # a resumed run appends redone groups: count each translated line once
            if part.exists():
                for row in part.read_text().splitlines():
                    done_ids.update(r["id"] for r in json.loads(row)["results"] if r.get("text"))
            done = len(done_ids)
        else:
            folder = self.DUB / "tts" / lang
            done = len(list(folder.glob("L*.wav"))) if folder.exists() else 0
        return done, total

    def update_step(self, step, logfile):
        tail = Path(logfile).read_text(errors="replace").splitlines()[-15:] if Path(logfile).exists() else []
        banner = self.banners.get(step.pk)
        text = "\n".join(tail)[-3500:]
        fields = {"log_tail": f"{banner}\n{text}" if banner else text, "updated_at": timezone.now()}
        pr = self.progress(step.key)
        if pr:
            fields.update(progress_done=pr[0], progress_total=pr[1])
        name, _, lang = step.key.partition(":")
        if name == "translate":  # tokens spent so far, live on the page
            self.record_translation_usage(lang)
        db(JobStep.objects.filter(pk=step.pk).update, **fields)
        self.changed()

    def environ(self, order=0, extra=None):
        """The environment of a step's script (also of the editor's requests, editing.py)."""
        return {
            **os.environ,
            "BENCH": str(self.B),
            "HF_HOME": str(self.B / "models/hf"),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            # who goes first when two runs are equally far from their part of the request slots (GLM_WEIGHT)
            "GLM_PRIORITY": f"{self.job.created_at.timestamp() + order / 1000:.3f}",
            "GLM_TIMEOUT": str(settings.DUBBING_GLM_TIMEOUT_S),
            "PATH": f"{self.B / 'bin'}:{os.environ.get('PATH', '')}",
            **(extra or {}),
        }

    def sh(self, cmd, step, logfile, env=None):
        """Run one command of a step: output to the step log, cancel polled every 2 s, StepError with the log tail."""
        full_env = self.environ(step.order, env)
        with open(logfile, "a") as f:
            f.write(f"\n$ {' '.join(map(str, cmd))}\n")
            f.flush()
            p = subprocess.Popen(
                [str(c) for c in cmd],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=str(self.B),
                env=full_env,
                start_new_session=True,  # own process group: a cancel stops the step and everything it started
            )
            with self.procs_lock:
                self.procs.add(p)
            # an LLM step: is the server still there? (no extra clock reads for other steps)
            llm = None
            if step.key.partition(":")[0] in LLM_STEPS:
                llm = {"next": time.monotonic() + LLM_PROBE_S, "down": None}
            try:
                last = 0.0
                while p.poll() is None:
                    time.sleep(2)
                    if self.stopping.is_set():
                        self.kill(p)
                        raise WorkerStopping
                    if time.monotonic() - last > 10:
                        last = time.monotonic()
                        self.update_step(step, logfile)
                        if self.cancel_requested():
                            self.kill(p)
                            raise Cancelled
                    if llm and time.monotonic() >= llm["next"]:
                        self.check_llm(p, step, logfile, llm)
                        llm["next"] = time.monotonic() + LLM_PROBE_S
            finally:
                with self.procs_lock:
                    self.procs.discard(p)
                self.banners.pop(step.pk, None)
        self.update_step(step, logfile)
        if p.returncode != 0:
            tail = Path(logfile).read_text(errors="replace").splitlines()[-25:]
            raise StepError(f"exit code {p.returncode}\n" + "\n".join(tail))

    def check_llm(self, p, step, logfile, llm):
        """An LLM step's script runs while its server stops answering (2026-12-12: GLM unreachable for an hour, the
        translation sat on "6 request(s) streaming: 0 tokens so far" and looked hung). The page says so at once; after
        DUBBING_LLM_STOP_MIN without an answer the script is stopped (its finished lines are kept in the partial file)
        and the step waits for the server like one that could not start, then continues by itself."""
        if llm_up():
            if llm["down"]:
                llm["down"] = None
                self.banners.pop(step.pk, None)
                self.update_step(step, logfile)
            return
        if llm["down"] is None:
            llm["down"] = (time.monotonic(), timezone.localtime().strftime("%H:%M"))
        t0, since = llm["down"]
        stop = settings.DUBBING_LLM_STOP_MIN
        if time.monotonic() - t0 >= stop * 60:
            with open(logfile, "a") as f:
                f.write(f"no connection to the LLM server since {since}: requests stopped, waiting for the server\n")
            self.kill(p)
            raise LLMUnavailable(
                f"no connection to the LLM server since {since} - requests stopped after {stop:g} min", since=since
            )
        self.banners[step.pk] = (
            f"LLM server not answering since {since} (no connection). If it is still down {stop:g} min later, the "
            "requests stop and the step waits for the server, then continues by itself; finished lines are kept."
        )
        self.update_step(step, logfile)

    def request_stop(self):
        """The worker's SIGTERM handler: every running step command (and what it started) gets SIGTERM now; the step
        threads then finish killing them, raise WorkerStopping, and run() hands the job to the next worker."""
        self.stopping.set()
        with self.procs_lock:
            procs = list(self.procs)
        for p in procs:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)

    @staticmethod
    def kill(p):
        for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                return
            try:
                p.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    @staticmethod
    def gpu_free_gb():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout
            return float(out.split()[0]) / 1024
        except Exception:
            return None

    def need_gpu(self, gb, step):
        """Wait until the GPU really has `gb` free (a process outside the studio may hold it): up to
        DUBBING_GPU_MAX_WAIT_MIN, not counting the time other studio steps hold it (they finish by themselves)."""
        deadline = time.monotonic() + settings.DUBBING_GPU_MAX_WAIT_MIN * 60
        while (free := self.gpu_free_gb()) is not None and free < gb:
            if resources.evict("gpu"):  # the editor's voice model, kept ready and not in use: it gives way
                continue
            if len([h for h in resources.holders("gpu") if not h.get("evictable")]) > 1:  # our own steps, no stranger
                deadline = time.monotonic() + settings.DUBBING_GPU_MAX_WAIT_MIN * 60
            elif time.monotonic() > deadline:
                raise StepError(
                    f"GPU busy for {settings.DUBBING_GPU_MAX_WAIT_MIN} min: {free:.1f} GB free, {gb} needed"
                )
            self.wait(step, 60, f"GPU busy: {free:.1f} GB free, {gb} GB needed - waiting for another process")

    def duration_s(self, path):
        err = subprocess.run([self.ff, "-i", str(path)], capture_output=True, text=True).stderr
        mm = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
        return (int(mm.group(1)) * 3600 + int(mm.group(2)) * 60 + float(mm.group(3)) if mm else None), err

    # ------------------------------------------------------------------ steps
    def st_fetch(self, step, logfile, _lang):
        self.C.mkdir(parents=True, exist_ok=True)
        self.seed_from_parent()
        free = shutil.disk_usage(self.B).free / 2**30
        if free < settings.DUBBING_MIN_FREE_GB:
            raise StepError(f"low disk space: {free:.0f} GB free, {settings.DUBBING_MIN_FREE_GB} GB needed")
        if not self.media():
            job = self.job
            if job.source_file:
                dst = self.C / f"source{Path(job.source_file.name).suffix.lower() or '.mp4'}"
                tmp = dst.with_suffix(dst.suffix + ".part")
                with job.source_file.open("rb") as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 8 * 2**20)
                os.replace(tmp, dst)
                db(Job.objects.filter(pk=job.pk).update, source_bytes=dst.stat().st_size)  # the copy in the bucket
            elif job.source_url:
                ytdlp = str(self.B / "envs/tools/bin/yt-dlp")
                self.sh(
                    [
                        ytdlp,
                        "--no-playlist",
                        "--no-progress",
                        "--write-info-json",
                        "--ffmpeg-location",
                        self.ff,
                        "-f",
                        YTDLP_FORMAT,
                        "--merge-output-format",
                        "mp4",
                        "-o",
                        str(self.C / "source.%(ext)s"),
                        job.source_url,
                    ],
                    step,
                    logfile,
                )
                info = self.C / "source.info.json"
                if info.exists() and not job.title:
                    job.title = (json.loads(info.read_text()).get("title") or "")[:300]
                    job.save(update_fields=["title", "updated_at"])
            else:
                raise InputError("neither a link nor an uploaded file")
        src = self.media()
        if not src:
            raise StepError("the download produced no file")  # network hiccup: retried
        dur, probe = self.duration_s(src)
        if dur is None or "Audio:" not in probe:
            raise InputError("the file has no audio track or ffmpeg cannot read it")
        if self.job.media_seconds != round(dur, 1):
            self.job.media_seconds = round(dur, 1)
            db(Job.objects.filter(pk=self.job.pk).update, media_seconds=self.job.media_seconds)
        if dur > settings.DUBBING_MAX_HOURS * 3600:
            raise InputError(f"video too long: {dur / 3600:.1f} h (max {settings.DUBBING_MAX_HOURS} h)")
        if not (self.C / "audio_16k.wav").exists():
            tmp = self.C / "audio_16k.tmp.wav"
            self.sh(
                [self.ff, "-y", "-loglevel", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", tmp], step, logfile
            )
            os.replace(tmp, self.C / "audio_16k.wav")
        (self.C / "clip.json").write_text(
            json.dumps(
                {
                    "file": f"content/{src.name}",
                    "title": self.job.title or src.name,
                    "description": f"{self.src}, {dur / 60:.1f} min",
                },
                ensure_ascii=False,
            )
        )

        if self.job.use_captions and self.job.source_url:
            self.fetch_captions(step, logfile)

    def seed_from_parent(self):
        """A version of another job (job.parent, e.g. the same video by its YouTube captions) starts from that job's
        work: the media, recognition, diarization, lines, voiceprints, cast and voice stems are taken over (big audio /
        video files as hard links - no extra disk, and they outlive the original's folder), so only translation,
        voicing and the mix run again. Without the original's folder (deleted meanwhile) the job simply runs in full."""
        parent = self.job.parent
        if parent is None or self.media():
            return
        src = self.B / "runs" / f"studio_{parent.uid.hex[:12]}"
        if not (src / "content").exists():
            return
        big = {".wav", ".mp4", ".m4a", ".webm", ".mkv", ".mov", ".flac", ".mp3"}

        def link_or_copy(a, b):
            if Path(a).suffix.lower() in big:
                try:
                    os.link(a, b)
                    return b
                except OSError:
                    pass
            return shutil.copy2(a, b)

        for sub in ("content", "diar_results"):
            if (src / sub).exists():
                shutil.copytree(src / sub, self.J / sub, copy_function=link_or_copy, dirs_exist_ok=True)
        self.DUB.mkdir(parents=True, exist_ok=True)
        for f in (
            "manifest.json",
            "roles.json",
            "voiceprints.json",
            "line_moves.json",
            "line_cast.json",
        ):  # not roles_log: the cast was paid by the original
            if (src / "dub" / f).exists():
                shutil.copy2(src / "dub" / f, self.DUB / f)
        if (src / "dub/stems").exists():
            shutil.copytree(src / "dub/stems", self.DUB / "stems", copy_function=link_or_copy, dirs_exist_ok=True)
        self.set_asr()  # the original's recognition, whichever engine made it

    def fetch_captions(self, step, logfile):
        """The video's own captions in the source language, when the site has them (best effort, never fails the
        step): the uploader's subtitles, else the site's automatic captions of the ORIGINAL audio ("<lang>-orig" on
        YouTube; never machine translations). For a job made "by the captions" (job.use_captions) they become the
        lines' text (dub_captions.py): 2026-12-09, an anime episode - YouTube's captions had the dragon's distorted
        lines right where both our ASRs failed."""
        info = self.C / "source.info.json"
        if not info.exists() or list(self.C.glob("captions.*.json3")):
            return
        meta = json.loads(info.read_text())
        manual, auto = meta.get("subtitles") or {}, meta.get("automatic_captions") or {}
        if self.src in manual:
            flags, lang = ["--write-subs"], self.src
        elif f"{self.src}-orig" in auto:
            flags, lang = ["--write-auto-subs"], f"{self.src}-orig"
        else:
            return
        try:
            self.sh(
                [
                    str(self.B / "envs/tools/bin/yt-dlp"),
                    "--skip-download",
                    "--no-playlist",
                    "--no-progress",
                    *flags,
                    "--sub-langs",
                    lang,
                    "--sub-format",
                    "json3",
                    "-o",
                    str(self.C / "captions.%(ext)s"),
                    self.job.source_url,
                ],
                step,
                logfile,
            )
            (self.C / "captions.json").write_text(
                json.dumps({"lang": lang, "kind": "manual" if flags[0] == "--write-subs" else "auto"})
            )
        except StepError as e:
            log.warning("dubbing_captions_failed", job=str(self.job.uid), error=str(e)[:200])

    def st_separate(self, step, logfile, _lang):
        if not (self.DUB / "stems/separate.json").exists():
            self.need_gpu(4, step)
            self.sh([self.py("dub"), self.S / "dub_separate.py", self.media(), self.DUB / "stems"], step, logfile)

    def st_stt(self, step, logfile, _lang):
        words = self.C / f"words_{self.asr}.json"
        if words.exists():
            return
        if not (self.C / "segments.json").exists():
            stem = self.DUB / "stems/vocals_16k.wav"
            cmd = [self.py("hf4"), self.S / "vad_segment.py"] + (["--stem", stem] if stem.exists() else [])
            self.sh(cmd, step, logfile, env={"STT_RUN": self.J.name})
        self.need_gpu(8, step)
        if self.src == "uz":
            self.sh([self.py("hf5"), self.S / "asr_words.py", "--asr", "ovoz", "--items", self.C], step, logfile)
        elif self.asr == "cohere":
            # Whisper first: where it hears words and Cohere does not, Cohere tries that phrase again, cut tight
            alt = self.C / "words_whisper.json"
            if not alt.exists():
                cmd = [self.py("fw"), self.S / "asr_words_intl.py", self.C, "--lang", self.src, "--engine", "whisper"]
                cmd += ["--name", "whisper", "--no-speech", "0.6"]
                self.sh(cmd, step, logfile, env=self.fw_env())
            stem = self.DUB / "stems/vocals_16k.wav"
            cmd = [self.py("cohere"), self.S / "asr_words_cohere.py", self.C, "--lang", self.src, "--alt", alt]
            self.sh(cmd + (["--stem", stem] if stem.exists() else []), step, logfile)
        else:
            env = None
            if self.src == "ar":
                env = self.fw_env()
            self.sh(
                [
                    self.py("fw" if self.src == "ar" else "qwenasr"),
                    self.S / "asr_words_intl.py",
                    self.C,
                    "--lang",
                    self.src,
                    "--name",
                    self.asr,
                ],
                step,
                logfile,
                env=env,
            )
        if not words.exists():
            raise StepError(f"speech recognition did not write {words.name}")

    def st_diarize(self, step, logfile, _lang):
        if not self.spk_words.exists():
            self.diarize(step, logfile)
        if not (self.spk_words.parent / "voice_turns.json").exists():
            # a short exchange with no long pause can come out as one speaker's turn: sentences whose pitch and
            # voice belong to someone else go to that speaker (or a label of their own)
            stem = self.DUB / "stems/vocals_16k.wav"
            self.sh([self.py("nemotron"), self.S / "diar_voice_turns.py", self.spk_words, stem], step, logfile)

    def diarize(self, step, logfile):
        self.need_gpu(6, step)
        if not (self.J / "diar_results/offline/3D-Speaker__campp/diarization.rttm").exists():
            self.sh([self.py("3dspeaker"), self.S / "diar_misc.py", "3dspeaker", "--items", self.C], step, logfile)
        if not (self.J / "diar_results/offline/3D-Speaker__campp__overlap1s/diarization.rttm").exists():
            self.sh(
                [self.py("nemotron"), self.S / "diar_make_overlap_variants.py", "--overlaps", "1", "--items", self.C],
                step,
                logfile,
            )
        self.sh(
            [
                self.py("nemotron"),
                self.S / "diar_rebuild_transcripts.py",
                "--voice",
                "--items",
                self.C,
                "--only",
                "offline/3D-Speaker__campp__overlap1s",
                "--words",
                f"words_{self.asr}.json",
                "--suffix",
                f"_{self.asr}",
                "--voice-kw",
                VOICE_KW,
            ],
            step,
            logfile,
            env={"CAMPP_WORKERS": "4"},
        )

    def st_lines(self, step, logfile, _lang):
        if not (self.DUB / "manifest.json").exists():
            self.sh(
                [
                    self.py("dub"),
                    self.S / "dub_episode_lines.py",
                    self.J.name,
                    self.DUB,
                    "--words",
                    self.spk_words,
                    "--lang",
                    self.src,
                ],
                step,
                logfile,
            )

        caps = list(self.C.glob("captions.*.json3")) if self.job.use_captions else []
        if self.job.use_captions and not caps and self.job.source_url:
            self.fetch_captions(step, logfile)  # the fetch step may have met a passing network error
            caps = list(self.C.glob("captions.*.json3"))
            if not caps:  # never a "captions" version that silently has our recognition's text
                raise StepError(
                    f"The video has no YouTube captions in the original language ({self.src}): "
                    "this version cannot take its text from them"
                )
        if caps and "captions" not in json.loads((self.DUB / "manifest.json").read_text()):
            # the video's own captions (fetch): their words become the lines' text, our ASR stays as text_asr
            # (phrases our recognition missed entirely become new lines, with the diarization's speaker there)
            rttm = self.spk_words.parent / "diarization.rttm"
            cmd = [self.py("dub"), self.S / "dub_captions.py", self.DUB, caps[0]]
            self.sh(cmd + (["--rttm", rttm] if rttm.exists() else []), step, logfile)
        if not (self.DUB / "voiceprints.json").exists():  # whose voice each line is: the voicing pools by character
            self.sh([self.py("nemotron"), self.S / "dub_voiceprints.py", self.DUB], step, logfile)
        if self.src not in ("uz", "ar") and "asr_alt" not in json.loads((self.DUB / "manifest.json").read_text()):
            # a second ASR (Whisper) hears every line again; where the two disagree the translator sees both
            self.sh(
                [self.py("fw"), self.S / "dub_asr_alt.py", self.DUB, "--lang", self.src],
                step,
                logfile,
                env=self.fw_env(),
            )

    def fw_env(self):
        """CTranslate2 (faster-whisper) needs the CUDA 12 libraries shipped as pip wheels in envs/fw."""
        sp = next((self.B / "envs/fw/lib").glob("python3*/site-packages"))
        libs = ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc")
        return {"LD_LIBRARY_PATH": ":".join(str(sp / f"nvidia/{x}/lib") for x in libs)}

    def st_cast(self, step, logfile, _lang):
        """Who says every phrase (GLM reads the script and sees a frame per phrase): the words get the character's
        label before the lines are built. A job whose lines were cast before 2026-12-16 (roles.json, no
        line_cast.json) keeps its cast."""
        if (self.DUB / "line_cast.json").exists() or (self.DUB / "roles.json").exists():
            return
        if not llm_up():
            raise LLMUnavailable("the LLM server does not answer")
        early = (self.DUB / "manifest.json").exists()  # an interrupted older job: its lines came before the cast
        try:
            self.sh(
                [
                    self.py("dub"),
                    self.S / "dub_line_cast.py",
                    self.DUB,
                    self.spk_words,
                    "--lang",
                    self.src,
                    "--title",
                    self.job.title or "",
                    "--voiceprint-python",
                    self.py("nemotron"),
                    *(["--video", src] if (src := self.media()) else []),
                ],
                step,
                logfile,
            )
        except LLMUnavailable:
            raise
        except StepError as e:
            if not llm_up():
                raise LLMUnavailable(str(e)) from e
            raise
        db(usage.record, self.job, "cast", model=LLM_MODEL, **usage.from_cast(self.DUB / "roles_log.json"))
        self.changed()
        if early:
            for f in ("manifest.json", "voiceprints.json"):
                (self.DUB / f).unlink(missing_ok=True)
            self.st_lines(step, logfile, None)

    def st_translate(self, step, logfile, lang):
        out = self.DUB / f"translate_glm_{lang}_log.json"
        if not (out.exists() and json.loads(out.read_text()).get("failed") == 0):
            if not llm_up():  # do not start a run that can only fail: wait for the server first
                raise LLMUnavailable("the LLM server does not answer")
            slots = settings.DUBBING_LLM_SLOTS or 8  # 0: the keys are in the key file (one key)
            self.sh(
                [
                    self.py("dub"),
                    self.S / "dub_translate_scene.py",
                    self.DUB,
                    "--src",
                    self.src,
                    "--langs",
                    lang,
                    "--episode-script",
                    self.spk_words,
                    "--roles",
                    self.DUB / "roles.json",
                    # Reasoning for meaning only (no syllable numbers: GLM recounts every variant otherwise),
                    # length fixed without reasoning (3 versions, our counter picks). Test set: same meaning
                    # quality as counting in the reasoning, ~2-6x fewer tokens (2026-12-04).
                    "--batch",
                    "12",
                    "--count",
                    "none",
                    "--fix",
                    "versions",
                    "--fix-effort",
                    "low",
                    "--fallback-at",
                    "3",
                    "--max-tokens",
                    "0",
                    "--tok-s",
                    "37",
                    "--workers",
                    str(slots),  # every key's slots: glm_client.py divides them between the translations running now
                    "--slots",
                    str(max(1, round(slots * self.job.lang_share(lang) / 100))),
                    "--tag",
                    f"glm_{lang}",
                    "--resume",
                    "--approved",
                ],
                step,
                logfile,
                # 1 = an equal part with every other translation, of this job or another; the sliders shift it
                env={"GLM_WEIGHT": f"{self.job.lang_share(lang) * len(self.job.target_langs) / 100:.3f}"},
            )
        res = json.loads(out.read_text())
        self.record_translation_usage(lang)
        if res.get("failed"):
            raise LLMUnavailable(f"{res['failed']} lines not translated (LLM errors)")

    def st_tts(self, step, logfile, lang):
        info = self.DUB / "tts" / lang / "runs.json"
        if info.exists():
            data = json.loads(info.read_text())
            # done = this translation, nothing failed, and every line checked by ear (older runs had no check)
            if (
                not data.get("failed")
                and data.get("translations") == f"translate_glm_{lang}_log.json"
                and "max_cer" in data
            ):
                return
        self.need_gpu(10, step)
        self.sh(
            [
                self.py("omnivoice"),
                self.S / "dub_episode_tts.py",
                self.DUB,
                lang,
                "--translations",
                self.DUB / f"translate_glm_{lang}_log.json",
                "--check-python",  # Uzbek is checked by Ovoz, Kyrgyz / Tajik / Turkmen by GigaAM, the rest by Whisper
                self.py("hf4" if lang in ("ky", "tg", "tk") else "hf5"),
                "--voiceprint-python",  # one voice per character: CAM++ fingerprints of the takes (envs/nemotron)
                self.py("nemotron"),
            ],
            step,
            logfile,
        )

    def safe_name(self):
        t = re.sub(r"[^\w\- ]+", "", self.job.title or "episode", flags=re.UNICODE).strip().replace(" ", "_")
        return (t or "episode")[:60]

    def st_mix(self, step, logfile, lang):
        if not (self.DUB / f"mix_{lang}.json").exists():
            self.sh(
                [
                    self.py("dub"),
                    self.S / "dub_mix.py",
                    self.DUB,
                    lang,
                    self.media(),
                    "--name",
                    self.safe_name(),
                    "--translations",
                    self.DUB / f"translate_glm_{lang}_log.json",
                ],
                step,
                logfile,
            )

    def st_report(self, step, logfile, _lang):
        for lang in self.job.target_langs:
            self.sh([self.py("dub"), self.S / "dub_episode_page.py", self.DUB, f"glm_{lang}", lang], step, logfile)
        self.publish_outputs()

    def publish_outputs(self, only=None):
        """Upload the results to the storage (MinIO / S3) as JobOutput rows; replaces an earlier upload.
        only: one language (the editor built its video again), the others stay as they are."""
        name = self.safe_name()
        want = []
        for lang in [only] if only else self.job.target_langs:
            want += [
                (JobOutput.Kind.VIDEO, lang, self.DUB / f"{name}.{lang}.mp4"),
                (JobOutput.Kind.AUDIO, lang, self.DUB / f"dub_{lang}.m4a"),
                (JobOutput.Kind.SUBTITLES, lang, self.DUB / f"{name}.{lang}.srt"),
                (JobOutput.Kind.PAGE, lang, self.DUB / f"translation_glm_{lang}_{lang}.html"),
            ]
        for old in self.job.outputs.filter(lang=only) if only else self.job.outputs.all():
            old.file.delete(save=False)
            old.delete()
        for kind, lang, path in want:
            if path.exists():
                with open(path, "rb") as f:
                    out = JobOutput(job=self.job, kind=kind, lang=lang, size=path.stat().st_size)
                    out.file.save(path.name, File(f), save=True)

    def record_translation_usage(self, lang):
        numbers = usage.from_translation(
            self.DUB / f"translate_glm_{lang}_log.json", self.DUB / f"translate_glm_{lang}_partial.jsonl"
        )
        if numbers["requests"]:
            db(usage.record, self.job, f"translate:{lang}", lang=lang, model=LLM_MODEL, **numbers)

    # ------------------------------------------------------------------ main loop
    def run(self):
        """The job's steps as a graph: a step starts as soon as the steps it needs are done (deps) and the host
        resource it holds is free (NEEDS, shared with the other jobs). A failed step stops only what depends on it -
        another language goes on being voiced and mixed - and the job then fails; resume redoes the rest."""
        job = self.job
        ensure_steps(job)
        for d in (self.C, self.DUB, self.LOGS):
            d.mkdir(parents=True, exist_ok=True)
        db(
            Job.objects.filter(pk=job.pk).update,
            state=Job.State.RUNNING,
            error="",
            started_at=job.started_at or timezone.now(),
            finished_at=None,
            work_dir=str(self.J),
            updated_at=timezone.now(),
        )
        self.changed()
        steps = {st.key: st for st in job.steps.order_by("order")}
        keys = list(steps)
        done = {k for k, st in steps.items() if st.state == JobStep.State.DONE}
        running, failed, failure, cancelled, handed_over = {}, set(), None, False, False
        pool = ThreadPoolExecutor if settings.DUBBING_PARALLEL_STEPS else _Inline
        with pool(max_workers=len(keys)) as ex:
            while True:
                if not (cancelled or self.stopping.is_set()):
                    if self.cancel_requested():
                        cancelled = True
                    else:
                        for k in keys:
                            if k in done or k in running or k in failed:
                                continue
                            if all(d in done for d in deps(k, keys)):
                                running[k] = ex.submit(self.step_thread, steps[k])
                if not running:
                    break
                wait_futures(list(running.values()), timeout=2, return_when=FIRST_COMPLETED)
                for k in [k for k, f in running.items() if f.done()]:
                    exc, step = running.pop(k).exception(), steps[k]
                    self.measure()  # the page shows how much the job keeps on the host
                    if exc is None:
                        done.add(k)
                        db(
                            JobStep.objects.filter(pk=step.pk).update,
                            state=JobStep.State.DONE,
                            finished_at=timezone.now(),
                        )
                    elif isinstance(exc, WorkerStopping):
                        handed_over = True
                        self.stopping.set()  # nothing new starts; the running steps stop too
                        db(JobStep.objects.filter(pk=step.pk).update, state=JobStep.State.PENDING, error="")
                    elif isinstance(exc, Cancelled):
                        cancelled = True
                        db(
                            JobStep.objects.filter(pk=step.pk).update,
                            state=JobStep.State.CANCELLED,
                            finished_at=timezone.now(),
                            error="cancelled",
                        )
                    else:
                        log.warning("dubbing_step_failed", job=str(job.uid), step=k, error=str(exc)[:500])
                        db(
                            JobStep.objects.filter(pk=step.pk).update,
                            state=JobStep.State.FAILED,
                            finished_at=timezone.now(),
                            error=str(exc)[-4000:],
                        )
                        failed.add(k)
                        failure = failure or (step, exc)
                    self.changed()
        if cancelled:
            return self.finish(Job.State.CANCELLED, "cancelled")
        if handed_over or (self.stopping.is_set() and len(done) < len(keys)):
            # the next worker continues this job: finished steps are kept, interrupted ones start over / resume
            db(Job.objects.filter(pk=job.pk).update, state=Job.State.QUEUED, error="", updated_at=timezone.now())
            from .tasks import enqueue  # here: tasks imports this module

            enqueue(job)
            self.changed()
            log.warning("dubbing_job_handed_over", job=str(job.uid))
            return Job.State.QUEUED
        if failure:
            step, exc = failure
            return self.finish(Job.State.FAILED, f"{step.title}: {str(exc).splitlines()[0][:300]}")
        state = self.finish(Job.State.DONE, "")
        self.make_versions()
        return state

    def make_versions(self):
        """The versions asked for when the job was created (job.captions_version): made once it is done, so they start
        from its finished work. A problem here is logged and never fails the finished job."""
        job = self.job
        if not (job.captions_version and job.is_youtube and not job.use_captions):
            return
        from .versions import captions_child, make_captions_version  # here: versions imports this module

        try:
            if db(captions_child, job) is None:
                new = db(make_captions_version, job)
                log.info("dubbing_captions_version_made", job=str(job.uid), version=str(new.uid))
        except Exception as e:  # the job itself is done: never fail it here
            log.warning("dubbing_captions_version_failed", job=str(job.uid), error=str(e))

    def measure(self):
        try:
            db(Job.objects.filter(pk=self.job.pk).update, work_bytes=host.dir_bytes(self.J))
        except Exception as e:  # a size is never worth failing a job
            log.warning("dubbing_measure_failed", job=str(self.job.uid), error=str(e)[:200])

    def step_thread(self, step):
        """One step (in its own thread): wait for its host resource - the reason is shown on the page, cancel and
        worker stop honoured - then run it with the self-healing rules and give the resource back."""
        try:
            db(
                JobStep.objects.filter(pk=step.pk).update,
                state=JobStep.State.RUNNING,
                started_at=timezone.now(),
                finished_at=None,
                error="",
                log_tail="",
                updated_at=timezone.now(),
            )
            self.changed()
            log.info("dubbing_step_start", job=str(self.job.uid), step=step.key)
            need = NEEDS[step.key.partition(":")[0]]
            if need is None:
                return self.run_step(step)
            kind, amount = need
            owner = f"{(self.job.title or 'job')[:40]}/{self.job.uid.hex[:8]}/{step.key}"
            told = {"at": 0.0}

            def on_wait(text):
                if self.stopping.is_set():
                    raise WorkerStopping
                if time.monotonic() - told["at"] >= 15:  # status + heartbeat, not a DB write every poll
                    told["at"] = time.monotonic()
                    self.note(step, text)
                    if self.cancel_requested():
                        raise Cancelled

            resources.acquire(kind, amount, owner, on_wait=on_wait)
            try:
                return self.run_step(step)
            finally:
                resources.release(kind, owner)
        finally:
            if settings.DUBBING_PARALLEL_STEPS:
                connection.close()  # this thread's own database connection

    def run_step(self, step):
        """One step with the self-healing rules: wait for the LLM / retry transient failures / fail bad input."""
        runners = {
            "fetch": self.st_fetch,
            "separate": self.st_separate,
            "stt": self.st_stt,
            "diarize": self.st_diarize,
            "lines": self.st_lines,
            "cast": self.st_cast,
            "translate": self.st_translate,
            "tts": self.st_tts,
            "mix": self.st_mix,
            "report": self.st_report,
        }
        name, _, lang = step.key.partition(":")
        logfile = self.LOGS / f"{step.key.replace(':', '_')}.log"
        retries, llm_rounds_up = 0, 0
        llm_deadline = time.monotonic() + settings.DUBBING_LLM_MAX_WAIT_H * 3600
        while True:
            try:
                runners[name](step, logfile, lang)
                return
            except (Cancelled, InputError):
                raise
            except LLMUnavailable as e:
                log.warning("dubbing_llm_unavailable", job=str(self.job.uid), step=step.key, error=str(e)[:300])
                if llm_up():
                    # the server answers but some lines failed: a short pause, then the rest; not forever
                    llm_rounds_up += 1
                    if llm_rounds_up > 3:
                        raise StepError(f"{e} - still failing after 3 rounds while the LLM server answers") from e
                    self.wait(step, 60, f"{e}; the LLM server answers - retrying the remaining lines in 1 min")
                else:
                    self.wait_for_llm(step, llm_deadline, since=e.since)
            except Exception as e:
                if name in LLM_STEPS and not llm_up():
                    self.wait_for_llm(step, llm_deadline)
                    continue
                retries += 1
                if retries > settings.DUBBING_STEP_RETRIES:
                    raise
                pause = 120 * 2 ** (retries - 1)
                log.warning(
                    "dubbing_step_retry", job=str(self.job.uid), step=step.key, attempt=retries, error=str(e)[:300]
                )
                first = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                self.wait(
                    step,
                    pause,
                    f"failed ({first}) - retry {retries}/{settings.DUBBING_STEP_RETRIES} in {pause // 60} min",
                )

    def finish(self, state, error):
        db(
            Job.objects.filter(pk=self.job.pk).update,
            state=state,
            error=error,
            finished_at=timezone.now(),
            cancel_requested=False,
            updated_at=timezone.now(),
        )
        self.changed()
        log.info("dubbing_job_finished", job=str(self.job.uid), state=state)
        return state
