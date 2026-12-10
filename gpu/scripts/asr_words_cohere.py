"""English speech recognition: Cohere Transcribe 2.0 (CohereLabs/cohere-transcribe-2.0, Apache-2.0) with its own word
timestamps, plus a second look at what it missed. Same output as asr_words.py / asr_words_intl.py so diarization and the
dubbing steps work unchanged: <item>/words_cohere.json = [{"word", "start", "end"}] (word with its trailing punctuation)
+ words_cohere_stats.json.

Comparison 2026-12-09 (Solo Leveling S3 Episodes 1 and 2, reference = the YouTube captions, WER): Cohere 4.7 % (with
the holes pass 4.0 %), Parakeet TDT v3 6.4, Whisper large-v3 6.6, Qwen3-ASR 7.8 (the engine before), Voxtral Mini 8.5,
Granite Speech 4.1 10.5, Canary-Qwen 11.7. Cohere's chunks are the pipeline's VAD chunks (<= 25 s): chunks of at most
8 s were worse (7.3 %) - the model needs the context.

Holes: in a long chunk Cohere may skip a phrase said in an odd voice next to normal speech (a dragon's distorted roar
"Human must die. I will kill you all." - recognised word for word when cut alone). Whisper (words_whisper.json, made
before in envs/fw) rarely hears words where nobody speaks, so a run of its words with no Cohere word near them marks
such a hole: the span is cut tight (the mix and the voice stem, 3 paddings), recognised again, and the text most of
the 6 variants agree on is added when it is Latin, not only interjections, and either shares a content word with
Whisper's or at least 2 variants agree on it and it has 2+ words (2026-12-09 on both episodes: the dragon line added,
nothing added where nobody speaks; 2026-12-10: Whisper heard "Show them the stars on the close away!" there, so the
content-word check alone threw away "Human Master, I will kill you" that 2 of 6 variants agreed on).
Hub kernels are off (USE_HUB_KERNELS=NO): transformers would fetch a Triton RMSNorm kernel that needs a C compiler,
and the GPU host has none; the plain PyTorch layers give the same result.
Usage: asr_words_cohere.py <item dir> [--lang en] [--alt <item>/words_whisper.json] [--stem vocals_16k.wav]
Env: envs/cohere (transformers >= 5.27)"""
import argparse
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import soundfile as sf

os.environ["USE_HUB_KERNELS"] = "NO"

ap = argparse.ArgumentParser()
ap.add_argument("item")
ap.add_argument("--lang", default="en")
ap.add_argument("--alt", default="", help="the second ASR's words (Whisper): where it hears words and Cohere does not")
ap.add_argument("--stem", default="", help="the voice stem (16 kHz mono): holes are also tried on it")
args = ap.parse_args()
item = Path(args.item)
MODEL = "CohereLabs/cohere-transcribe-2.0"
NEAR = 0.2          # a Whisper word with a Cohere word within this (s) is not in a hole
RUN_GAP = 0.5       # Whisper words closer than this form one run
MIN_RUN = 0.3       # shorter runs are not tried again (s)
PADS = (0.1, 0.25, 0.4)
INTERJ = re.compile(r"^(?:o|oh|ah|a|uh|um|hm|m|mhm|huh|ha|hah|heh|he|ho|hoh|ugh|argh|gah|whoa|wow|ow|ouch|ops|eh|er|"
                    r"erm|aw|phew|pf|pft|tsk|sh|oy|e|ey|hey|yeah|yes|no|ok|okay)$")
STOP = {"the", "and", "you", "your", "for", "that", "this", "are", "was", "with", "have", "not", "but", "all", "his",
        "her", "she", "him", "they", "them", "our", "out", "what", "who", "how", "can", "will", "just", "now"}

wav, sr = sf.read(str(item / "audio_16k.wav"), dtype="float32")
assert sr == 16000
stem = None
if args.stem and Path(args.stem).exists():
    stem, _ = sf.read(args.stem, dtype="float32")
    stem = stem.mean(1) if stem.ndim > 1 else stem
chunks = [dict(start=s["start"], end=s["end"]) for s in json.loads((item / "segments.json").read_text())]
print(f"{len(chunks)} chunks, {sum(c['end'] - c['start'] for c in chunks):.0f} s of audio, Cohere Transcribe 2.0",
      flush=True)

t0 = time.perf_counter()
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # noqa: E402

proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, device_map="cuda")
load_s = time.perf_counter() - t0
tmpdir = tempfile.TemporaryDirectory()
TMP = Path(tmpdir.name) / "clip.wav"


def recognise(y, offset):
    """Words of one clip: [(word with punctuation, start, end)] in the item's time."""
    if len(y) < sr // 10:
        return []
    sf.write(TMP, y, sr)
    inp = proc.apply_transcription_request(str(TMP), language=args.lang).to(model.device, dtype=model.dtype)
    out = model.generate(**inp, return_alignment_logits=True)
    text = proc.decode(out.sequences, skip_special_tokens=True)
    if not text[0].strip():
        return []
    ts = proc.align_word_timestamps(text, out.alignment_logits, inp["attention_mask"], language=args.lang,
                                    audio_chunk_index=inp["audio_chunk_index"])[0]["chunks"]
    return [(w["text"].strip(), round(offset + w["timestamp"][0], 3), round(offset + w["timestamp"][1], 3))
            for w in ts if w["text"].strip()]


def tokens(text):
    return [re.sub(r"(.)\1+", r"\1", w) for w in re.findall(r"[a-z0-9']+", text.lower())]


def only_interjections(text):
    t = tokens(text)
    return not t or all(INTERJ.match(w) for w in t)


t1 = time.perf_counter()
words = []
for k, c in enumerate(chunks):
    words += recognise(wav[int(c["start"] * sr):int(c["end"] * sr)], c["start"])
    if k % 25 == 0:
        print(f"  {k + 1}/{len(chunks)} chunks, {len(words)} words", flush=True)
transcribe_s = time.perf_counter() - t1

# ---- holes: runs of the second ASR's words with no Cohere word near them
holes, added = [], []
alt = json.loads(Path(args.alt).read_text()) if args.alt and Path(args.alt).exists() else []
free = [w for w in alt if not any(s < w["end"] + NEAR and e > w["start"] - NEAR for _, s, e in words)]
runs = []
for w in free:
    if runs and w["start"] - runs[-1][-1]["end"] < RUN_GAP:
        runs[-1].append(w)
    else:
        runs.append([w])
for run in runs:
    a, b = run[0]["start"], run[-1]["end"]
    heard = " ".join(w["word"] for w in run)
    if b - a < MIN_RUN or only_interjections(heard):
        continue
    variants = []
    for src in [wav] + ([stem] if stem is not None else []):
        for pad in PADS:
            s = max(0.0, a - pad)
            ws = recognise(src[int(s * sr):int((b + pad) * sr)], s)
            variants.append([w for w in ws if a - 0.15 <= (w[1] + w[2]) / 2 <= b + 0.15])
    norm = [" ".join(tokens(" ".join(w for w, _, _ in v))) for v in variants]
    votes = Counter(n for n in norm if n)
    entry = dict(start=round(a, 2), end=round(b, 2), whisper=heard, cohere="", agree=0, added=False, why="")
    if not votes:
        entry["why"] = "nothing heard"
        holes.append(entry)
        continue
    best, n = votes.most_common(1)[0]
    if n == 1:  # no two variants agree: the one most like the others
        best = max(votes, key=lambda x: sum(len(set(x.split()) & set(y.split())) for y in norm))
    pick = variants[norm.index(best)]
    text = " ".join(w for w, _, _ in pick)
    shared = {w for w in tokens(text) if len(w) >= 3 and w not in STOP} & set(tokens(heard))
    agreed = n >= 2 and len(tokens(text)) >= 2
    why = ("not Latin" if re.search(r"[^\x00-\x7f’‘“”—–…]", text) else "only interjections" if only_interjections(text)
           else "no word in common with Whisper and no 2 variants agree" if not (shared or agreed) else "")
    entry.update(cohere=text, agree=n, why=why, added=not why)
    holes.append(entry)
    if not why:
        added += [w for w in pick if not any(s < w[2] and e > w[1] for _, s, e in words)]
        print(f"  hole {a:.2f}-{b:.2f}: added {text!r} (Whisper: {heard!r}, {n}/{len(variants)} agree)", flush=True)

out = sorted(({"word": w, "start": s, "end": e} for w, s, e in words + added), key=lambda w: w["start"])
(item / "words_cohere.json").write_text(json.dumps(out, ensure_ascii=False))
stats = dict(engine="cohere", lang=args.lang, model="Cohere Transcribe 2.0", chunks=len(chunks), words=len(out),
             holes=holes, holes_added=sum(h["added"] for h in holes), words_added=len(added), load_s=round(load_s, 1),
             transcribe_s=round(transcribe_s, 1), total_s=round(time.perf_counter() - t0, 1))
(item / "words_cohere_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
print({k: v for k, v in stats.items() if k != "holes"})
