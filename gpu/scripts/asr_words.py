"""Word timestamps + speed for one ASR model on diarization items, and WER on held-out Uzbek read speech.
  --asr gigaam : ai-sage/GigaAM-Multilingual-v2 (RNN-T, e2e head)        -> run in envs/hf4
  --asr ovoz   : ali10x/ovoz-stt-v1-600m (GigaAM-v1 CTC fine-tune)        -> run in envs/hf5
Items: the same speech chunks for both models (<item>/vad_chunks.json from vad_chunks.py, or the STT benchmark's
content/segments.json for the real episodes). Writes <item>/words_<asr>.json and <item>/words_<asr>_stats.json.
--wer N: also transcribe N clips of DavronSherbaev/uzbekvoice-filtered (fixed seed, clean votes) -> diar/asr_wer_<asr>.json"""
import argparse
import io
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 16000
BENCH = Path.home() / "stt_bench"
ap = argparse.ArgumentParser()
ap.add_argument("--asr", choices=["gigaam", "ovoz"], required=True)
ap.add_argument("--items", nargs="*", default=[])
ap.add_argument("--wer", type=int, default=0)
args = ap.parse_args()

t0 = time.perf_counter()
if args.asr == "gigaam":
    from transformers import AutoModel
    model = AutoModel.from_pretrained("ai-sage/GigaAM-Multilingual-v2", revision="rnnt", trust_remote_code=True,
                                      language="uz", device="cuda", fp16_encoder=True).eval()

    def run(path, words=True):
        r = model.transcribe(path, word_timestamps=words, language="uz")["e2e"]
        return r.text, [(w.text, float(w.start), float(w.end)) for w in (r.words or [])]
else:
    from transformers import AutoModel
    model = AutoModel.from_pretrained("ali10x/ovoz-stt-v1-600m", trust_remote_code=True).cuda().eval()
    # Ovoz is CTC: every letter has its own frame. Its word builder glues letters into a word until the next space,
    # even when they are seconds apart (a breath "h" at 41.9 s + "Mana" at 44.1 s -> "HMana" starting at 41.9 s).
    # Split a word wherever two consecutive letters are more than SPLIT_GAP s apart.
    import sys as _sys
    SPLIT_GAP = 1.0
    SPLITS = []
    _mods = [m for name, m in list(_sys.modules.items()) if hasattr(m, "frames_to_words") and hasattr(m, "Word")] \
        if os.environ.get("OVOZ_SPLIT", "1") == "1" else []
    for _m in _mods:
        _orig = _m.frames_to_words

        def _split_words(tokenizer, token_ids, token_frames, frame_shift, _m=_m):
            out, chars, frames = [], [], []

            def commit():
                text = "".join(chars).strip()
                if text:
                    out.append(_m.Word(text=text, start=frames[0] * frame_shift, end=(frames[-1] + 1) * frame_shift))
                chars.clear()
                frames.clear()

            for tid, fr in zip(token_ids, token_frames):
                ch = tokenizer.id_to_str(tid)
                if ch.startswith("\u2581"):
                    commit()
                    ch = ch[1:]
                elif ch == " ":
                    commit()
                    continue
                if frames and not any(c.isalnum() for c in ch):
                    # punctuation is often emitted only after the following pause: keep it in the text, but do not
                    # let it stretch the word's end across the pause
                    chars.append(ch)
                    continue
                if frames and (fr - frames[-1]) * frame_shift > SPLIT_GAP and "".join(chars).strip():
                    SPLITS.append(("".join(chars), ch, round(frames[-1] * frame_shift, 2), round(fr * frame_shift, 2)))
                    commit()
                chars.append(ch)
                frames.append(fr)
            commit()
            return out
        _m.frames_to_words = _split_words
    print(f"patched frames_to_words in {len(_mods)} module(s)", flush=True)

    def run(path, words=True):
        r = model.transcribe(path, word_timestamps=words)
        return r.text, [(w.text, float(w.start), float(w.end)) for w in (r.words or [])]
load_s = time.perf_counter() - t0
LIMIT = 24.99                                    # GigaAM-v1 family refuses >= 25 s
tmp = Path(tempfile.mkdtemp())


def chunks_of(item):
    p = item / "vad_chunks.json"
    if p.exists():
        return json.loads(p.read_text())
    return [dict(start=s["start"], end=s["end"]) for s in json.loads((item / "segments.json").read_text())]


def cut(wav, s, e, name="c.wav"):
    if e - s > LIMIT:
        d = (e - s - LIMIT) / 2 + 0.001
        s, e = s + d, e - d
    p = tmp / name
    sf.write(str(p), wav[int(s * SR):int(e * SR)], SR, subtype="PCM_16")
    return str(p), s


run(cut(np.zeros(SR * 2, np.float32), 0, 2)[0])  # warm-up
for item in map(Path, args.items):
    wav, sr = sf.read(str(item / "audio_16k.wav"), dtype="float32")
    assert sr == SR
    words, proc = [], 0.0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for c in chunks_of(item):
            path, off = cut(wav, c["start"], c["end"])
            torch.cuda.synchronize()
            t = time.perf_counter()
            _, ws = run(path)
            torch.cuda.synchronize()
            proc += time.perf_counter() - t
            words += [dict(word=w.strip(), start=round(off + s, 3), end=round(off + e, 3)) for w, s, e in ws if w.strip()]
    (item / f"words_{args.asr}.json").write_text(json.dumps(words, ensure_ascii=False))
    if args.asr == "ovoz":
        print(f"  {item}: words split at letter gaps > {SPLIT_GAP} s: {len(SPLITS)} {SPLITS[:40]}", flush=True)
        SPLITS.clear()
    st = dict(asr=args.asr, audio_seconds=round(len(wav) / SR, 1), processing_seconds=round(proc, 2),
              x_realtime=round(len(wav) / SR / proc, 1), load_seconds=round(load_s, 1), words=len(words),
              gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20))
    (item / f"words_{args.asr}_stats.json").write_text(json.dumps(st))
    print(item, st, flush=True)

if args.wer:
    import pyarrow.parquet as pq

    def norm(t):
        t = t.lower()
        t = re.sub(r"[ʻʼ‘’`´']", "'", t)
        t = re.sub(r"[^\w' -]+", " ", t).replace("-", " ")
        return " ".join(t.split())

    def ed(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, y in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
        return d[-1]

    # shard 2 of 28: not one of the two shards the simulated conversations were built from
    src = sorted((BENCH / "diar/src/uzbekvoice/data").glob("*.parquet"))
    pf = BENCH / "diar/src/uzbekvoice/wer_shard.parquet"
    if not pf.exists():
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("DavronSherbaev/uzbekvoice-filtered", "data/train-00002-of-00028.parquet",
                            repo_type="dataset")
        Path(pf).write_bytes(Path(p).read_bytes())
    t = pq.read_table(pf, columns=["path", "sentence", "duration", "downvotes_count", "upvotes_count", "client_id"])
    d = t.to_pydict()
    idx = [i for i in range(len(d["sentence"])) if d["sentence"][i] and 2 <= (d["duration"][i] or 0) <= 15
           and (d["downvotes_count"][i] or 0) == 0 and (d["upvotes_count"][i] or 0) >= 1]
    random.Random(7).shuffle(idx)
    idx = idx[:args.wer]
    E = N = CE = CN = 0
    rows, proc, aud = [], 0.0, 0.0
    with torch.inference_mode():
        for i in idx:
            a, sr = sf.read(io.BytesIO(d["path"][i]["bytes"]), dtype="float32")
            a = a.mean(1) if a.ndim > 1 else a
            if sr != SR:
                import torchaudio
                a = torchaudio.functional.resample(torch.from_numpy(a), sr, SR).numpy()
            path, _ = cut(a, 0, len(a) / SR, "w.wav")
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            hyp, _ = run(path, words=False)
            torch.cuda.synchronize()
            proc += time.perf_counter() - t1
            aud += len(a) / SR
            r, h = norm(d["sentence"][i]).split(), norm(hyp).split()
            E += ed(r, h)
            N += len(r)
            CE += ed(list(" ".join(r)), list(" ".join(h)))
            CN += len(" ".join(r))
            rows.append(dict(ref=d["sentence"][i], hyp=hyp))
    res = dict(asr=args.asr, clips=len(idx), audio_minutes=round(aud / 60, 1), WER=round(100 * E / N, 2),
               CER=round(100 * CE / CN, 2), x_realtime=round(aud / proc, 1), samples=rows[:40])
    (BENCH / f"diar/asr_wer_{args.asr}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print({k: v for k, v in res.items() if k != "samples"}, flush=True)
