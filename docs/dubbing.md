# Dubbing pipeline: the GPU host

The web part (Django, Postgres, Redis, Celery, nginx) runs in Docker exactly as the template describes. The dubbing
work itself runs **on the GPU host, outside Docker**, in one Celery worker that serves the `gpu` queue: every step is
a subprocess in its own model environment (`~/stt_bench/envs/<name>`), the GPU and the models stay where they are.

```
browser ──▶ nginx ──▶ backend (Docker) ──▶ Postgres / Redis (Docker, also published on 127.0.0.1)
   │                       │ run_job → queue "gpu"
   │ presigned PUT         ▼
   └──────────────▶ MinIO ◀── GPU worker (host, `make gpu-worker`) ──▶ ~/stt_bench/envs/* + GPU
                     ▲            reads the upload, writes mp4 / m4a / srt / translation table
                     └─ video player and downloads (public bucket URLs)
```

## Steps of a job

| Step | What | Environment |
|---|---|---|
| fetch | link → `yt-dlp` (H.264 first, ≤1080p); file → copied from the bucket; checks: audio track, ≤ `DUBBING_MAX_HOURS`, free disk | `tools` |
| separate | voice / background (Demucs htdemucs_ft) | `dub` |
| stt | VAD chunks (Silero), then words with timestamps: **uz** → Ovoz; **en/ru/zh/fr/es** → Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B; **ar** → faster-whisper large-v3 | `hf4`, `hf5`, `qwenasr`, `fw` |
| diarize | 3D-Speaker CAM++, 1 s overlap at speaker changes, word → speaker with CAM++ voice checks | `3dspeaker`, `nemotron` |
| lines | lines (one speaker, pauses < 0.8 s, cut at sentence ends), emotion2vec+, speaker pitch | `dub` |
| cast | who is who (GLM, whole script); if the reasoning runs out of tokens, a second request writes the list from its notes | `dub` |
| translate:&lt;lang&gt; | GLM with the whole episode script, 6 lines per request (smaller after a request that does not fit the 300 s limit), lines that miss their syllable range are sent back, 1–2 lines that never fit are translated without reasoning; resumes from its partial file | `dub` |
| tts:&lt;lang&gt; | OmniVoice; voice and emotion cloned from the line itself (≥ 2 s) or the speaker's reference line; duration = the line's slot | `omnivoice` |
| mix:&lt;lang&gt; | dub over the background stem, loudness matched per line, ×1.3 max speed-up, mp4 with the dub (track 1) and the original (track 2), srt | `dub` |
| report | translation table per language; all results uploaded to the bucket | `dub` |

A step whose outputs exist is skipped, so **Resume** continues a failed / stopped job where it stopped. **Stop**
sets a flag; the worker kills the running step's process group within ~10 s.

## Setting up the GPU host

Requirements: Docker with Compose (installed by the administrator), `uv`, the NVIDIA driver, and the model
environments in `~/stt_bench` (the research setup; package lists in `gpu/envs/*.txt`, one uv venv each:
`3dspeaker dub fw hf4 hf5 nemotron omnivoice qwenasr tools`), plus `~/stt_bench/bin/ffmpeg`, the CAM++ model
(`diar/models/campp.onnx`), the 3D-Speaker repo (`diar/repos/3D-Speaker`) and the HF cache (`models/hf`).

The worker installs the backend into `backend/.venv` on Python 3.13 (the image's version; `UV_PYTHON`). One
dependency (django-stdimage, from git) needs `msgfmt` to build. Without sudo, unpack gettext into user space once:
`cd /tmp && apt-get download gettext && dpkg -x gettext_*.deb ~/stt_bench/syslibs/root` — the worker script uses it
only for that install step.

1. Clone this repo on the GPU host and create `.env` with **`./scripts/init_env.sh`** (generates every secret; a
   hand-copied `.env.example` keeps `CHANGE_ME` and prod refuses to start). Then in `.env`: `ENVIRONMENT=prod`
   (the registry image has no dev packages), `DJANGO_BEHIND_TLS=False` when the studio is reached over plain HTTP
   (SSH tunnel / private network, no TLS proxy in front). Then `make minio` (shared MinIO + bucket) and
   `make prod deploy`; the entrypoint migrates and creates the admin from `DJANGO_SUPERUSER_*`.
   Postgres and Redis are published on `127.0.0.1:${HOST_DB_PORT}` / `127.0.0.1:${HOST_REDIS_PORT}` for the
   worker (localhost only). Postgres keeps the password it was first started with: if the stack was ever started
   with a placeholder password, drop the (still empty) volumes once: `docker compose -f docker-compose.prod.yml down -v`.
2. In `.env`: `DUBBING_BENCH_DIR` (default `~/stt_bench`), and `DJANGO_MINIO_CUSTOM_URL` = the address the
   **browser** uses for the bucket — uploads go straight from the browser to MinIO (presigned PUT), and videos play
   from it. MinIO's default CORS allows any origin; with S3 or a locked-down MinIO allow `PUT` from the studio origin.
3. LLM key: the translation scripts read `~/stt_bench/.secrets/llm_url` and `llm_key` (chmod 600) — never put the
   key in `.env`, code or logs. The shared GLM rules (≤ 8 parallel requests, backoff, 300 s timeout, one run per key)
   are enforced in `gpu/scripts/glm_client.py`.
4. Start the worker: `tmux new -d -s gpuworker 'make gpu-worker 2>&1 | tee -a gpu_worker.log'` (or a `systemd --user`
   service with `Restart=always`). Without it jobs stay `queued`. On start it marks jobs that a previous worker left
   running as failed, so they can be resumed.
5. Open `http://<host>:${APP_PORT}/` → log in (admin login) → the studio. Through the bastion forward both the app
   and MinIO (uploads and video go straight to the bucket):
   `ssh -N -L 8050:127.0.0.1:8050 -L 9000:127.0.0.1:9000 dubbing` → `http://localhost:8050`
   (`DJANGO_MINIO_CUSTOM_URL=http://localhost:9000`).

Disk: a 50-minute episode takes ~3 GB on the host (stems, voiced lines, mixes) and ~0.5 GB per language in the bucket.
Deleting a job in the studio removes its bucket files; `make gpu-cleanup` lists the host work folders of deleted jobs
and `make gpu-cleanup delete` removes them.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| translate step fails with "N lines not translated" | the LLM server was unreachable (HTTP 000 / timeouts). Resume when it is back: only those lines are redone. |
| a step fails with "GPU busy" | another process holds GPU memory (e.g. a vLLM server). Free it and resume. |
| a job waits at "Who is who" / translation | another run is using the LLM key (`GLM_WAIT_LOCK`, up to `DUBBING_GLM_WAIT_LOCK` s). |
| upload fails in the browser | the browser cannot reach `DJANGO_MINIO_CUSTOM_URL`, or CORS on the bucket blocks `PUT`. |
| video does not play in Safari | the source was AV1; links are fetched as H.264 first, uploaded files are used as they are. |
| Arabic STT: `libcublas.so.12` not found | the runner sets `LD_LIBRARY_PATH` to the CUDA libs inside `envs/fw`; check they are installed there. |
