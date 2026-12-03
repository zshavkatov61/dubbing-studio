"""Runs one dubbing job on the GPU host (called by the Celery task in the `gpu` queue).

Every step is a subprocess in its own model environment under DUBBING_BENCH_DIR (~/stt_bench/envs/<name>), running a
script from DUBBING_SCRIPTS_DIR (the repo's gpu/scripts). Work files live in <bench>/runs/studio_<uid>/ (the layout the
STT / diarization scripts expect).

Robustness:
- a step is skipped when its outputs exist, so a resumed job continues where it stopped (translation also resumes
  inside the step from its partial file);
- cancel: the API sets Job.cancel_requested; the runner polls it while a step runs and kills the step's process group;
- a failed step stores the log tail as the error; the job can be resumed after the cause is fixed;
- GPU memory and disk space are checked before the heavy steps;
- the GLM rules (<= 8 parallel, backoff, 300 s timeout, one run per key) are enforced by gpu/scripts/glm_client.py;
  GLM_WAIT_LOCK makes a job wait for another GLM run instead of failing.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

from django.conf import settings
from django.core.files import File
from django.db import transaction
from django.utils import timezone

import structlog

from .languages import asr_for
from .models import Job, JobOutput, JobStep
from .steps import plan

log = structlog.get_logger(__name__)

VOICE_KW = '{"voice_smooth": false, "refine": false, "short_exclusive": false}'
YTDLP_FORMAT = (
    "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]/bv*+ba/b"
)


class StepError(Exception):
    pass


class Cancelled(Exception):
    pass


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
        self.B = Path(settings.DUBBING_BENCH_DIR).expanduser()
        self.S = Path(settings.DUBBING_SCRIPTS_DIR).expanduser()
        self.J = self.B / "runs" / f"studio_{job.uid.hex[:12]}"
        self.C, self.DUB, self.LOGS = self.J / "content", self.J / "dub", self.J / "logs"
        self.src = job.src_lang
        self.asr = asr_for(self.src)[0]
        self.spk_words = self.J / f"diar_results/offline/3D-Speaker__campp__overlap1s/speaker_words_{self.asr}.json"
        self.ff = str(self.B / "bin/ffmpeg")

    # ------------------------------------------------------------------ helpers
    def py(self, env):
        return str(self.B / f"envs/{env}/bin/python")

    def media(self):
        files = [p for p in self.C.glob("source.*") if p.suffix not in (".json", ".part", ".ytdl")]
        return files[0] if files else None

    def cancel_requested(self) -> bool:
        return Job.objects.filter(pk=self.job.pk, cancel_requested=True).exists()

    def progress(self, key):
        name, _, lang = key.partition(":")
        man = self.DUB / "manifest.json"
        if name not in ("translate", "tts") or not man.exists():
            return None
        total = len(json.loads(man.read_text())["lines"])
        if name == "translate":
            part = self.DUB / f"translate_glm_{lang}_partial.jsonl"
            done = sum(len(json.loads(x)["results"]) for x in part.read_text().splitlines()) if part.exists() else 0
        else:
            folder = self.DUB / "tts" / lang
            done = len(list(folder.glob("L*.wav"))) if folder.exists() else 0
        return done, total

    def update_step(self, step, logfile):
        tail = Path(logfile).read_text(errors="replace").splitlines()[-15:] if Path(logfile).exists() else []
        fields = {"log_tail": "\n".join(tail)[-4000:], "updated_at": timezone.now()}
        pr = self.progress(step.key)
        if pr:
            fields.update(progress_done=pr[0], progress_total=pr[1])
        JobStep.objects.filter(pk=step.pk).update(**fields)

    def sh(self, cmd, step, logfile, env=None):
        """Run one command of a step: output to the step log, cancel polled every 2 s, StepError with the log tail."""
        full_env = {
            **os.environ,
            "BENCH": str(self.B),
            "HF_HOME": str(self.B / "models/hf"),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "GLM_WAIT_LOCK": str(settings.DUBBING_GLM_WAIT_LOCK),
            "PATH": f"{self.B / 'bin'}:{os.environ.get('PATH', '')}",
            **(env or {}),
        }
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
            last = 0.0
            while p.poll() is None:
                time.sleep(2)
                if time.monotonic() - last > 10:
                    last = time.monotonic()
                    self.update_step(step, logfile)
                    if self.cancel_requested():
                        self.kill(p)
                        raise Cancelled
        self.update_step(step, logfile)
        if p.returncode != 0:
            tail = Path(logfile).read_text(errors="replace").splitlines()[-25:]
            raise StepError(f"exit code {p.returncode}\n" + "\n".join(tail))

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

    def need_gpu(self, gb):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout
            free = float(out.split()[0]) / 1024
        except Exception:
            return
        if free < gb:
            raise StepError(f"GPU busy: {free:.1f} GB free, {gb} GB needed (another process on the GPU?)")

    def duration_s(self, path):
        err = subprocess.run([self.ff, "-i", str(path)], capture_output=True, text=True).stderr
        mm = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
        return (int(mm.group(1)) * 3600 + int(mm.group(2)) * 60 + float(mm.group(3)) if mm else None), err

    # ------------------------------------------------------------------ steps
    def st_fetch(self, step, logfile, _lang):
        self.C.mkdir(parents=True, exist_ok=True)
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
                raise StepError("neither a link nor an uploaded file")
        src = self.media()
        if not src:
            raise StepError("the download produced no file")
        dur, probe = self.duration_s(src)
        if dur is None or "Audio:" not in probe:
            raise StepError("the file has no audio track or ffmpeg cannot read it")
        if dur > settings.DUBBING_MAX_HOURS * 3600:
            raise StepError(f"video too long: {dur / 3600:.1f} h (max {settings.DUBBING_MAX_HOURS} h)")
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

    def st_separate(self, step, logfile, _lang):
        if not (self.DUB / "stems/separate.json").exists():
            self.need_gpu(22)
            self.sh([self.py("dub"), self.S / "dub_separate.py", self.media(), self.DUB / "stems"], step, logfile)

    def st_stt(self, step, logfile, _lang):
        words = self.C / f"words_{self.asr}.json"
        if words.exists():
            return
        if not (self.C / "segments.json").exists():
            self.sh([self.py("hf4"), self.S / "vad_segment.py"], step, logfile, env={"STT_RUN": self.J.name})
        self.need_gpu(8)
        if self.src == "uz":
            self.sh([self.py("hf5"), self.S / "asr_words.py", "--asr", "ovoz", "--items", self.C], step, logfile)
        else:
            env = None
            if self.src == "ar":  # CTranslate2 needs the CUDA 12 libraries shipped as pip wheels in envs/fw
                sp = next((self.B / "envs/fw/lib").glob("python3*/site-packages"))
                env = {
                    "LD_LIBRARY_PATH": ":".join(
                        str(sp / f"nvidia/{x}/lib") for x in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc")
                    )
                }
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
        if self.spk_words.exists():
            return
        self.need_gpu(6)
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

    def st_cast(self, step, logfile, _lang):
        if not (self.DUB / "roles.json").exists():
            self.sh([self.py("dub"), self.S / "dub_roles.py", self.DUB, "--src", self.src], step, logfile)
        rl = self.DUB / "roles_log.json"
        if rl.exists():
            tries = [t for t in json.loads(rl.read_text()).get("tries", []) if t]
            self.add_usage(
                "cast",
                requests=len(tries),
                completion_tokens=sum((t.get("usage") or {}).get("completion_tokens", 0) for t in tries),
                prompt_tokens=sum((t.get("usage") or {}).get("prompt_tokens", 0) for t in tries),
            )

    def st_translate(self, step, logfile, lang):
        out = self.DUB / f"translate_glm_{lang}_log.json"
        if not (out.exists() and json.loads(out.read_text()).get("failed") == 0):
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
                    "--batch",
                    "6",
                    "--count",
                    "quick",
                    "--max-tokens",
                    "0",
                    "--tok-s",
                    "37",
                    "--workers",
                    "8",
                    "--tag",
                    f"glm_{lang}",
                    "--resume",
                    "--approved",
                ],
                step,
                logfile,
            )
        res = json.loads(out.read_text())
        self.add_usage(f"translate:{lang}", requests=res.get("http_requests"), completion_tokens=res.get("tokens"))
        if res.get("failed"):
            raise StepError(f"{res['failed']} lines not translated (LLM unavailable?) - resume the job to retry them")

    def st_tts(self, step, logfile, lang):
        info = self.DUB / "tts" / lang / "runs.json"
        if info.exists():
            data = json.loads(info.read_text())
            if not data.get("failed") and data.get("translations") == f"translate_glm_{lang}_log.json":
                return
        self.need_gpu(10)
        self.sh(
            [
                self.py("omnivoice"),
                self.S / "dub_episode_tts.py",
                self.DUB,
                lang,
                "--translations",
                self.DUB / f"translate_glm_{lang}_log.json",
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

    def publish_outputs(self):
        """Upload the results to the storage (MinIO / S3) as JobOutput rows; replaces an earlier upload."""
        name = self.safe_name()
        want = []
        for lang in self.job.target_langs:
            want += [
                (JobOutput.Kind.VIDEO, lang, self.DUB / f"{name}.{lang}.mp4"),
                (JobOutput.Kind.AUDIO, lang, self.DUB / f"dub_{lang}.m4a"),
                (JobOutput.Kind.SUBTITLES, lang, self.DUB / f"{name}.{lang}.srt"),
                (JobOutput.Kind.PAGE, lang, self.DUB / f"translation_glm_{lang}_{lang}.html"),
            ]
        for old in self.job.outputs.all():
            old.file.delete(save=False)
            old.delete()
        for kind, lang, path in want:
            if path.exists():
                with open(path, "rb") as f:
                    out = JobOutput(job=self.job, kind=kind, lang=lang, size=path.stat().st_size)
                    out.file.save(path.name, File(f), save=True)

    def add_usage(self, key, **values):
        with transaction.atomic():
            job = Job.objects.select_for_update().get(pk=self.job.pk)
            job.usage[key] = {k: v for k, v in values.items() if v is not None}
            job.save(update_fields=["usage", "updated_at"])

    # ------------------------------------------------------------------ main loop
    def run(self):
        job = self.job
        ensure_steps(job)
        for d in (self.C, self.DUB, self.LOGS):
            d.mkdir(parents=True, exist_ok=True)
        Job.objects.filter(pk=job.pk).update(
            state=Job.State.RUNNING,
            error="",
            started_at=job.started_at or timezone.now(),
            finished_at=None,
            work_dir=str(self.J),
            updated_at=timezone.now(),
        )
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
        for step in job.steps.order_by("order"):
            if step.state == JobStep.State.DONE:
                continue
            name, _, lang = step.key.partition(":")
            if self.cancel_requested():
                return self.finish(Job.State.CANCELLED, "cancelled")
            JobStep.objects.filter(pk=step.pk).update(
                state=JobStep.State.RUNNING,
                started_at=timezone.now(),
                finished_at=None,
                error="",
                updated_at=timezone.now(),
            )
            logfile = self.LOGS / f"{step.key.replace(':', '_')}.log"
            log.info("dubbing_step_start", job=str(job.uid), step=step.key)
            try:
                runners[name](step, logfile, lang)
            except Cancelled:
                JobStep.objects.filter(pk=step.pk).update(
                    state=JobStep.State.CANCELLED, finished_at=timezone.now(), error="cancelled"
                )
                return self.finish(Job.State.CANCELLED, "cancelled")
            except Exception as e:
                log.warning("dubbing_step_failed", job=str(job.uid), step=step.key, error=str(e)[:500])
                JobStep.objects.filter(pk=step.pk).update(
                    state=JobStep.State.FAILED, finished_at=timezone.now(), error=str(e)[-4000:]
                )
                return self.finish(Job.State.FAILED, f"{step.title}: {str(e).splitlines()[0][:300]}")
            JobStep.objects.filter(pk=step.pk).update(state=JobStep.State.DONE, finished_at=timezone.now())
        return self.finish(Job.State.DONE, "")

    def finish(self, state, error):
        Job.objects.filter(pk=self.job.pk).update(
            state=state, error=error, finished_at=timezone.now(), cancel_requested=False, updated_at=timezone.now()
        )
        log.info("dubbing_job_finished", job=str(self.job.uid), state=state)
        return state
