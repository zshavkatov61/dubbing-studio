"""Split the episode into voice and background with Demucs (htdemucs_ft), at the original 44.1 kHz; the track is
kept in RAM and only one segment at a time goes to the GPU (a few GB of video memory for any length).
Usage: dub_separate.py <input audio/video> <out dir>   (env: envs/dub)
Writes vocals_44k.wav (mono), background_44k.wav (stereo), vocals_16k.wav (mono), separate.json (timing)."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
FF = str(Path.home() / "stt_bench/bin/ffmpeg")
SR = 44100
raw = subprocess.run([FF, "-v", "error", "-i", str(src), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                     capture_output=True, check=True).stdout
mix = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()           # (2, n)
t0 = time.perf_counter()
model = get_model("htdemucs_ft").cuda().eval()
load_s = time.perf_counter() - t0
x = torch.from_numpy(mix)
ref = x.mean(0)
x = (x - ref.mean()) / ref.std()
t0 = time.perf_counter()
# The track stays in RAM: Demucs moves each ~8 s segment to the GPU and adds its output up on the track's device, so the
# GPU holds the models and one segment (a few GB) instead of the whole episode and its four stems (22 GB for 51 min).
# The arithmetic is the same, so the stems are too (2026-12-07: identical to the all-on-GPU run).
with torch.no_grad():
    stems = apply_model(model, x[None], device="cuda", shifts=1, split=True, overlap=0.25, progress=False)[0]
stems = (stems * ref.std() + ref.mean()).numpy()                             # (4, 2, n)
sep_s = time.perf_counter() - t0
names = model.sources                                                         # drums, bass, other, vocals
voc = stems[names.index("vocals")]
bg = sum(stems[i] for i, n in enumerate(names) if n != "vocals")
sf.write(out / "vocals_44k.wav", voc.mean(0), SR, subtype="FLOAT")
sf.write(out / "background_44k.wav", bg.T, SR, subtype="FLOAT")
v16 = subprocess.run([FF, "-v", "error", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-i", "-", "-ar", "16000",
                      "-f", "f32le", "-"], input=voc.mean(0).astype(np.float32).tobytes(), capture_output=True,
                     check=True).stdout
sf.write(out / "vocals_16k.wav", np.frombuffer(v16, dtype=np.float32), 16000, subtype="FLOAT")
info = dict(model="htdemucs_ft", source=str(src), seconds=mix.shape[1] / SR, load_s=round(load_s, 1),
            separate_s=round(sep_s, 1), gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20))
(out / "separate.json").write_text(json.dumps(info, indent=1))
print(info)
