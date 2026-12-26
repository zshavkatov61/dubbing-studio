#!/usr/bin/env python3
"""Is this GPU host ready for the studio's pipeline steps? (`make gpu-check`; stdlib only, runs on the system python3)

Checks the GPU, disk, tools, the 10 model environments (they start and import their libraries, the GPU ones see CUDA;
`--quick` skips that), whether each env still matches its package list, the diarization files, the model weights in
the caches, the LLM key and the GPU worker. Every problem comes with the command that fixes it.
Exit code 1 when something required is missing.
Usage: scripts/gpu_check.py [--quick]
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv


def env_file() -> dict:
    out = {}
    f = REPO / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


CFG = {**env_file(), **os.environ}
BENCH = Path(os.path.expanduser(os.path.expandvars(CFG.get("DUBBING_BENCH_DIR", "~/stt_bench"))))
HF_HUB = BENCH / "models/hf/hub"
MS_HUB = Path.home() / ".cache/modelscope/hub/models"
CAMPP_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"
SPEAKERLAB_COMMIT = "065629c313eaf1a01c65c640c46d77e61e9607b4"
SETUP = "make gpu-setup"

# env -> (what it runs, import test, needs CUDA in torch)
ENVS = {
    "tools": ("yt-dlp, ffmpeg", "import yt_dlp, imageio_ffmpeg", False),
    "hf4": ("speech segments (Silero VAD)", "import torch, silero_vad", True),
    "hf5": ("STT Uzbek (Ovoz)", "import torch, transformers", True),
    "cohere": ("STT English (Cohere Transcribe 2.0)", "import torch, transformers", True),
    "qwenasr": ("STT ru/zh/fr/es (Qwen3-ASR)", "import torch, qwen_asr", True),
    "fw": ("STT Arabic, English second ASR (faster-whisper)", "import faster_whisper, ctranslate2", False),
    "3dspeaker": ("who speaks when (3D-Speaker)", "import torch, modelscope", True),
    "nemotron": ("speaker overlap + voice checks", "import numpy, soundfile, sherpa_onnx", False),
    "dub": ("Demucs, emotions, translation, mix", "import torch, demucs, funasr, soundfile", True),
    "omnivoice": ("voicing + Whisper check, pitch (Praat)", "import torch, omnivoice, parselmouth, scipy", True),
}
# (cache, repo id, what for)
MODELS = [
    ("hf", "ali10x/ovoz-stt-v1-600m", "STT Uzbek"),
    ("hf", "ai-sage/GigaAM-Multilingual-v2", "voicing check ky/tg/tk"),
    ("hf", "CohereLabs/cohere-transcribe-2.0", "STT English"),
    ("hf", "Qwen/Qwen3-ASR-1.7B", "STT ru/zh/fr/es"),
    ("hf", "Qwen/Qwen3-ForcedAligner-0.6B", "word timestamps"),
    ("hf", "Systran/faster-whisper-large-v3", "STT Arabic, second ASR"),
    ("hf", "k2-fsa/OmniVoice", "voicing"),
    ("hf", "openai/whisper-large-v3-turbo", "voicing check"),
    ("hf", "adefossez/HTDemucs-ft", "voice / background"),
    ("ms", "iic/emotion2vec_plus_large", "emotions"),
    ("ms", "iic/speech_campplus_sv_zh_en_16k-common_advanced", "diarization embeddings"),
    ("ms", "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "diarization VAD"),
]

rows, failed = [], 0


def report(group, name, ok, detail="", fix="", required=True):
    global failed
    state = "ok" if ok else ("MISSING" if required else "warn")
    if not ok and required:
        failed += 1
    rows.append((group, name, state, detail, "" if ok else fix))


def run(cmd, timeout=180, env=None, stdout_only=False):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout if stdout_only else p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def dir_bytes(p: Path) -> int:
    total = 0
    for root, _d, files in os.walk(p):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size  # follows the cache's symlinks to the blobs
            except OSError:
                pass
    return total


# ---------------------------------------------------------------- host
rc, out = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], 30)
report("host", "GPU", rc == 0, out.splitlines()[0] if rc == 0 and out else out[-120:],
       "install / fix the NVIDIA driver (a driver update needs a reboot)")
if BENCH.exists():
    free_gb = shutil.disk_usage(BENCH).free / 2**30
    min_gb = float(CFG.get("DUBBING_MIN_FREE_GB", 15))
    report("host", "disk", free_gb >= min_gb, f"{free_gb:.0f} GB free (jobs need {min_gb:g})", "free disk space")
report("host", "bench dir", BENCH.exists(), str(BENCH), SETUP)

# ---------------------------------------------------------------- tools
uv = shutil.which("uv") or (str(BENCH / "bin/uv") if (BENCH / "bin/uv").exists() else None)
report("tools", "uv", bool(uv), run([uv, "--version"])[1] if uv else "", SETUP)
ff = BENCH / "bin/ffmpeg"
rc, out = run([str(ff), "-version"], 30) if ff.exists() else (1, "")
report("tools", "ffmpeg", rc == 0, out.splitlines()[0][:60] if rc == 0 else str(ff), SETUP)
yt = BENCH / "envs/tools/bin/yt-dlp"
report("tools", "yt-dlp", yt.exists(), run([str(yt), "--version"], 30)[1] if yt.exists() else "", SETUP)

# ---------------------------------------------------------------- environments
for name, (what, imports, needs_cuda) in ENVS.items():
    py = BENCH / "envs" / name / "bin/python"
    if not py.exists():
        report("envs", name, False, what, SETUP)
        continue
    detail = what
    if not QUICK:
        code = imports + ("; import torch; assert torch.cuda.is_available(), 'torch sees no CUDA'" if needs_cuda else "")
        rc, out = run([str(py), "-c", code], 300)
        if rc != 0:
            report("envs", name, False, f"{what}: {out.splitlines()[-1][:90] if out else 'fails'}",
                   f"scripts/gpu_setup.sh --only envs --repair  (log: {BENCH}/logs/gpu_setup_env_{name}.log)")
            continue
    req = REPO / "gpu/envs" / f"{name}.txt"
    if uv and req.exists():
        rc, out = run([uv, "pip", "freeze"], 120, env={**os.environ, "VIRTUAL_ENV": str(BENCH / "envs" / name)},
                      stdout_only=True)  # uv says "Using Python ... environment at" on stderr
        def strip(lines):  # without the build tag (+cu132 / +cpu): the CUDA build of a package is the same release
            return {re.sub(r"\+(cu\d+|cpu)$", "", x) for x in lines}

        have, want = strip(out.splitlines()), strip(req.read_text().split())
        if rc == 0 and have != want:
            n = len(have ^ want)
            report("envs", f"{name} packages", False, f"{n} lines differ from gpu/envs/{name}.txt",
                   f"scripts/gpu_setup.sh --only envs --repair, or refresh the list from the env", required=False)
    report("envs", name, True, detail)

# ---------------------------------------------------------------- diarization files
m = BENCH / "diar/models/campp.onnx"
ok = m.exists() and hashlib.sha256(m.read_bytes()).hexdigest() == CAMPP_SHA256
report("diar", "CAM++ model", ok, str(m), "scripts/gpu_setup.sh --only diar")
r = BENCH / "diar/repos/3D-Speaker"
rc, out = run(["git", "-C", str(r), "rev-parse", "HEAD"], 30) if r.exists() else (1, "")
report("diar", "3D-Speaker repo", rc == 0 and out.strip() == SPEAKERLAB_COMMIT,
       f"{out.strip()[:7]}" if rc == 0 else str(r), "scripts/gpu_setup.sh --only diar")

# ---------------------------------------------------------------- model weights
for cache, repo_id, what in MODELS:
    if cache == "hf":
        d = HF_HUB / ("models--" + repo_id.replace("/", "--"))
        size = dir_bytes(d / "snapshots") if d.exists() else 0
    else:
        d = MS_HUB / repo_id
        size = dir_bytes(d) if d.exists() else 0
    report("models", repo_id, size > 2**20, f"{what}, {size / 2**30:.1f} GB" if size else what,
           "scripts/gpu_setup.sh --only models")

# ---------------------------------------------------------------- LLM and worker
sec = BENCH / ".secrets"
url_f, key_f = sec / "llm_url", sec / "llm_key"
n_env_keys = len([k for k in CFG.get("GLM_KEYS", "").split(",") if k.strip()])
if n_env_keys:  # GLM_KEYS in .env (comma-separated, rotated when one gets no answer); the URL still from llm_url
    env_f = REPO / ".env"
    have_key = url_f.exists()
    private = have_key and (env_f.stat().st_mode & 0o077) == 0 and (url_f.stat().st_mode & 0o077) == 0
    report("llm", "keys", have_key and private, f"{n_env_keys} in GLM_KEYS (.env 0600) + llm_url",
           f"chmod 600 {env_f} {url_f}")
else:
    have_key = url_f.exists() and key_f.exists() and key_f.stat().st_size > 0
    private = have_key and (key_f.stat().st_mode & 0o077) == 0
    report("llm", "key files", have_key and private, "llm_url + llm_key (0600)" if have_key else str(sec),
           f"see the end of {SETUP}'s output; chmod 600 {sec}/llm_*")
if have_key:
    url = url_f.read_text().strip().rstrip("/") + "/models"
    try:
        urllib.request.urlopen(url, timeout=15)
        up = True
    except urllib.error.HTTPError:
        up = True  # it answered (401 without the key is fine: the probe sends none)
    except Exception:
        up = False
    report("llm", "server", up, "answers" if up else "no answer", "check llm_url / the network", required=False)
rc, _ = run(["pgrep", "-f", "celery -A config worker -Q .* -n gpu@"], 10)
report("worker", "GPU worker", rc == 0, "running" if rc == 0 else "not running",
       "make gpu-cron (keeps it running) or make gpu-worker", required=False)
rc, _ = run(["pgrep", "-f", "celery -A config worker -Q .* -n edit@"], 10)
report("worker", "the editor's worker", rc == 0, "running" if rc == 0 else "not running",
       "make gpu-cron (keeps it running) or ./scripts/gpu_worker.sh edit", required=False)

# ---------------------------------------------------------------- report
w = max(len(r[1]) for r in rows)
group = None
for g, name, state, detail, fix in rows:
    if g != group:
        print(f"\n{g}")
        group = g
    print(f"  {name:<{w}}  {state:<7}  {detail}")
    if fix:
        print(f"  {'':<{w}}           fix: {fix}")
print(f"\n{'ready' if not failed else f'{failed} required item(s) missing'} ({BENCH})")
sys.exit(1 if failed else 0)
