"""Word timestamps for the 6 UN languages, same output as asr_words.py (Ovoz) so diarization and the dubbing steps work
unchanged: <item>/words_<name>.json = [{"word", "start", "end"}] (word with its trailing punctuation; Chinese: one
character per item) + words_<name>_stats.json.
Engines (research 2026-12-03, see translation-model-search / studio notes):
  qwen    - Qwen/Qwen3-ASR-1.7B text + Qwen/Qwen3-ForcedAligner-0.6B word times (Apache-2.0): en, zh, ru, fr, es
            (FLEURS en 3.35, zh 2.41 CER, ru 5.99, fr 4.75, es 3.36). Env: envs/qwenasr (qwen-asr pins transformers 4.57.6)
  whisper - faster-whisper large-v3 with word_timestamps (MIT): ar (the aligner has no Arabic). Env: envs/fw.
            Also English's second ASR (--engine whisper --name whisper --no-speech 0.6): asr_words_cohere.py looks
            for phrases Cohere missed where Whisper heard words
English itself goes through asr_words_cohere.py (Cohere Transcribe 2.0) since 2026-12-09.
Chunks: the item's VAD chunks (<item>/segments.json from vad_segment.py, <= 25 s), so timing matches the Ovoz path.
Usage: asr_words_intl.py <item dir> --lang en|ru|zh|fr|es|ar [--engine qwen|whisper] [--name qwen3|whisper]
       [--no-speech 0.6] [--batch 16]"""
import argparse
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("item")
ap.add_argument("--lang", required=True, choices=["en", "ru", "zh", "fr", "es", "ar"])
ap.add_argument("--name", default="")
ap.add_argument("--engine", choices=["qwen", "whisper"], default="", help="default: whisper for Arabic, else qwen")
ap.add_argument("--no-speech", type=float, default=1.0, help="Whisper: drop segments with no_speech_prob >= this")
ap.add_argument("--batch", type=int, default=16)
args = ap.parse_args()
item = Path(args.item)
ENGINE = args.engine or ("whisper" if args.lang == "ar" else "qwen")
NAME = args.name or ("whisper" if ENGINE == "whisper" else "qwen3")
QNAME = {"en": "English", "ru": "Russian", "zh": "Chinese", "fr": "French", "es": "Spanish"}
wav, sr = sf.read(str(item / "audio_16k.wav"), dtype="float32")
assert sr == 16000
chunks = [dict(start=s["start"], end=s["end"]) for s in json.loads((item / "segments.json").read_text())]
print(f"{len(chunks)} chunks, {sum(c['end'] - c['start'] for c in chunks):.0f} s of audio, engine {ENGINE}", flush=True)


def is_punct(ch):
    return unicodedata.category(ch)[0] == "P" or ch in "…"


def with_punct(text, items):
    """Aligner items carry bare words / characters; give each its trailing punctuation from the transcript."""
    out, pos = [], 0
    for it in items:
        w = (it.text or "").strip()
        if not w:
            continue
        k = text.find(w, pos)
        if k < 0:
            k = text.lower().find(w.lower(), pos)
        if k >= 0:
            end = k + len(w)
            while end < len(text) and is_punct(text[end]):
                end += 1
            w, pos = text[k:end], end
        out.append((w, float(it.start_time), float(it.end_time)))
    return out


words, t0 = [], time.perf_counter()
if ENGINE == "qwen":
    import torch
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0", max_inference_batch_size=args.batch,
        max_new_tokens=512, forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map="cuda:0"))
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for i in range(0, len(chunks), args.batch):
        part = chunks[i:i + args.batch]
        audio = [(wav[int(c["start"] * sr):int(c["end"] * sr)], sr) for c in part]
        res = model.transcribe(audio=audio, language=[QNAME[args.lang]] * len(part), return_time_stamps=True)
        for c, r in zip(part, res):
            for w, s, e in with_punct(r.text or "", list(r.time_stamps or [])):
                words.append(dict(word=w, start=round(c["start"] + s, 3), end=round(c["start"] + e, 3)))
        print(f"  {min(i + args.batch, len(chunks))}/{len(chunks)} chunks, {len(words)} words", flush=True)
else:
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for k, c in enumerate(chunks):
        segs, _ = model.transcribe(wav[int(c["start"] * sr):int(c["end"] * sr)], language=args.lang, beam_size=5,
                                   word_timestamps=True, vad_filter=False, condition_on_previous_text=False)
        for sg in segs:
            if sg.no_speech_prob >= args.no_speech:
                continue
            for w in sg.words or []:
                if w.word.strip():
                    words.append(dict(word=w.word.strip(), start=round(c["start"] + w.start, 3),
                                      end=round(c["start"] + w.end, 3)))
        if k % 25 == 0:
            print(f"  {k + 1}/{len(chunks)} chunks, {len(words)} words", flush=True)
words.sort(key=lambda w: w["start"])
(item / f"words_{NAME}.json").write_text(json.dumps(words, ensure_ascii=False))
stats = dict(engine=ENGINE, lang=args.lang, model=("Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B" if ENGINE == "qwen"
                                                     else "faster-whisper large-v3"),
             chunks=len(chunks), words=len(words), load_s=round(load_s, 1),
             transcribe_s=round(time.perf_counter() - t1, 1))
(item / f"words_{NAME}_stats.json").write_text(json.dumps(stats, indent=1))
print(stats)
