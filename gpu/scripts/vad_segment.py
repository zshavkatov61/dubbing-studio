"""Silero VAD -> speech chunks of <= MAX_SEC, cut at pauses. Same segments are used by every offline model.
Writes content/segments.json and content/segments/seg_XXX.wav (16 kHz mono)."""
import json
import sys

import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import AUDIO, SEG_DIR, SEG_JSON, SR, load_audio  # noqa: E402

MAX_SEC = 25.0      # several CTC models want <= 25-30 s
MERGE_GAP = 0.6     # merge speech islands separated by less than this (s)
PAD = 0.25          # context padding around each chunk (s)

wav = load_audio(AUDIO)
model = load_silero_vad()
ts = get_speech_timestamps(torch.from_numpy(wav), model, sampling_rate=SR, threshold=0.2,
                           min_speech_duration_ms=250, min_silence_duration_ms=150,
                           max_speech_duration_s=MAX_SEC - 2 * PAD, speech_pad_ms=0, return_seconds=True)
print(f"VAD islands: {len(ts)}, speech={sum(t['end']-t['start'] for t in ts):.1f}s of {len(wav)/SR:.1f}s")

# greedy merge of islands into chunks <= MAX_SEC, joining across short/medium pauses
chunks = []
for t in ts:
    if chunks and (t["end"] - chunks[-1]["start"] <= MAX_SEC - 2 * PAD) and (t["start"] - chunks[-1]["end"] <= 2.0):
        chunks[-1]["end"] = t["end"]
    else:
        chunks.append(dict(start=t["start"], end=t["end"]))

SEG_DIR.mkdir(parents=True, exist_ok=True)
for f in SEG_DIR.glob("*.wav"):
    f.unlink()
total = len(wav) / SR
out = []
for i, c in enumerate(chunks):
    s, e = max(0.0, c["start"] - PAD), min(total, c["end"] + PAD)
    fname = f"seg_{i:03d}.wav"
    sf.write(str(SEG_DIR / fname), wav[int(s * SR):int(e * SR)], SR, subtype="PCM_16")
    out.append(dict(idx=i, start=round(s, 3), end=round(e, 3), file=fname))
SEG_JSON.write_text(json.dumps(out, indent=1))
lens = np.array([o["end"] - o["start"] for o in out])
print(f"chunks: {len(out)}  len min/mean/max = {lens.min():.1f}/{lens.mean():.1f}/{lens.max():.1f}s  covered={lens.sum():.1f}s")
