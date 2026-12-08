"""Silero VAD -> speech chunks of <= MAX_SEC, cut at pauses. Same segments are used by every offline model.
Writes content/segments.json and content/segments/seg_XXX.wav (16 kHz mono).
--stem <Demucs vocals_16k.wav> (the studio): speech is also looked for on the voice stem, where music and effects are
gone - Silero on the stem (lower threshold) plus stretches where the stem is loud (distorted, shouted or whispered
voices Silero does not take for speech; the ASR decides what is speech there). 2026-12-08, an anime episode: two
phrases under loud music (5.7 % of the words) were missed on the mix alone and stayed in English in the dub."""
import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("--stem", default="", help="the voice stem (16 kHz mono): speech is looked for there too")
args = ap.parse_args()
STEM_THRESHOLD = 0.15   # Silero on the voice stem: no music to mistake for speech
LOUD_DB = -35.0         # a voice stem louder than this for LOUD_MIN_S is sent to the ASR as well
LOUD_MIN_S = 0.5

wav = load_audio(AUDIO)
model = load_silero_vad()


def vad(x, threshold):
    return get_speech_timestamps(torch.from_numpy(x), model, sampling_rate=SR, threshold=threshold,
                                 min_speech_duration_ms=250, min_silence_duration_ms=150,
                                 max_speech_duration_s=MAX_SEC - 2 * PAD, speech_pad_ms=0, return_seconds=True)


def loud(x, gap_s=0.3):
    """Stretches of >= LOUD_MIN_S where the stem is above LOUD_DB (gaps < gap_s bridged)."""
    hop = SR // 100
    n = len(x) // hop
    on = 10 * np.log10((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12) > LOUD_DB
    out, i, bridge = [], 0, int(gap_s * 100)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while j < n and on[j:j + bridge].any():
            j += 1
        if (j - i) / 100 >= LOUD_MIN_S:
            out.append(dict(start=i / 100, end=min(j, n) / 100))
        i = j
    return out


ts = vad(wav, 0.2)
print(f"VAD islands on the mix: {len(ts)}, speech={sum(t['end']-t['start'] for t in ts):.1f}s of {len(wav)/SR:.1f}s")
if args.stem:
    stem = load_audio(args.stem)[: len(wav)]
    more = vad(stem, STEM_THRESHOLD) + loud(stem)
    merged = []
    for t in sorted(ts + more, key=lambda t: t["start"]):
        if merged and t["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], t["end"])
        else:
            merged.append(dict(start=t["start"], end=t["end"]))
    long = []                                       # stem stretches may be long: keep chunks under MAX_SEC
    for t in merged:
        s0 = t["start"]
        while t["end"] - s0 > MAX_SEC - 2 * PAD:
            long.append(dict(start=s0, end=s0 + MAX_SEC - 2 * PAD))
            s0 += MAX_SEC - 2 * PAD
        long.append(dict(start=s0, end=t["end"]))
    print(f"+ the voice stem: {len(long)} islands, speech={sum(t['end']-t['start'] for t in long):.1f}s")
    ts = long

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
