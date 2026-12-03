"""Shared helpers for the Uzbek STT benchmark (stdlib + numpy + soundfile only)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BENCH = Path(os.environ.get("BENCH", Path.home() / "stt_bench"))
# STT_RUN=<name> -> a separate clip under runs/<name>/{content,results}; unset = the first clip (content/, results/)
RUN = os.environ.get("STT_RUN")
BASE = BENCH / "runs" / RUN if RUN else BENCH
CONTENT = BASE / "content"
AUDIO = CONTENT / "audio_16k.wav"
SEG_JSON = CONTENT / "segments.json"
SEG_DIR = CONTENT / "segments"
RESULTS = BASE / "results"
CLIP_JSON = CONTENT / "clip.json"  # {"file": ..., "title": ..., "description": ...}
SR = 16000


def clip_info():
    if CLIP_JSON.exists():
        return json.loads(CLIP_JSON.read_text())
    return {"file": "content/uz_reel_d516a6eb.mp4", "title": "Splay reel d516a6eb",
            "description": "Uzbek vertical drama, 8 min 46 s, dialogue + background music"}


def load_audio(path=AUDIO):
    wav, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, f"expected 16 kHz, got {sr}"
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def audio_duration(path=AUDIO):
    return sf.info(str(path)).duration


def load_segments():
    """List of dicts: {idx, start, end, path} produced by vad_segment.py."""
    segs = json.loads(SEG_JSON.read_text())
    for s in segs:
        s["path"] = str(SEG_DIR / s["file"])
    return segs


def fmt_ts(t, srt=False):
    t = max(0.0, float(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


def gpu_peak_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except Exception:
        pass
    return None


def reset_gpu_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def out_dir(kind, name):
    """kind: 'offline' or 'realtime'; name: folder name (model name)."""
    d = RESULTS / kind / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_results(d, segments, metrics, extra_files=None):
    """segments: list of {start, end, text}. Writes transcript.txt, transcript_timestamped.txt,
    subtitles.srt, segments.json, metrics.json into folder d."""
    d = Path(d)
    segments = [dict(s, text=(s.get("text") or "").strip()) for s in segments]
    (d / "segments.json").write_text(json.dumps(segments, ensure_ascii=False, indent=1))
    (d / "transcript.txt").write_text(
        "\n".join(s["text"] for s in segments if s["text"]) + "\n", encoding="utf-8")
    (d / "transcript_timestamped.txt").write_text(
        "\n".join(f"[{fmt_ts(s['start'])} -> {fmt_ts(s['end'])}] {s['text']}" for s in segments) + "\n",
        encoding="utf-8")
    srt, n = [], 0
    for s in segments:
        if not s["text"]:
            continue
        n += 1
        srt.append(f"{n}\n{fmt_ts(s['start'], True)} --> {fmt_ts(s['end'], True)}\n{s['text']}\n")
    (d / "subtitles.srt").write_text("\n".join(srt), encoding="utf-8")
    metrics = dict(metrics)
    metrics.setdefault("audio_file", clip_info()["file"])
    metrics.setdefault("audio_seconds", round(audio_duration(), 2))
    if metrics.get("processing_seconds") is not None:
        metrics["rtf"] = round(metrics["processing_seconds"] / metrics["audio_seconds"], 4)
        metrics["x_realtime"] = round(1 / max(metrics["rtf"], 1e-9), 1)
    metrics["words"] = sum(len(s["text"].split()) for s in segments)
    (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    for fname, content in (extra_files or {}).items():
        p = d / fname
        p.write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"[saved] {d}  words={metrics['words']}  rtf={metrics.get('rtf')}")


def stream_lag_stats(words_with_emit):
    """words_with_emit: list of (word_end_sec, emitted_at_audio_sec). Returns lag stats (s)."""
    lags = [max(0.0, e - w) for w, e in words_with_emit if w is not None and e is not None]
    if not lags:
        return None
    a = np.array(lags)
    return {"mean": round(float(a.mean()), 3), "p50": round(float(np.median(a)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3), "n": len(lags)}


def merge_committed(committed):
    """Join streamed committed fragments {start,end,text} into readable lines
    (new line on pause > 0.8 s, sentence end, or > 15 s). Fragments from separate updates may lack a
    separating space (faster-whisper words carry their own leading space), so add one when needed."""
    segs, cur = [], None
    for c in committed:
        if cur and (c["start"] - cur["end"] > 0.8 or cur["text"].rstrip()[-1:] in ".?!"
                    or c["end"] - cur["start"] > 15):
            segs.append(cur)
            cur = None
        if cur is None:
            cur = dict(start=c["start"], end=c["end"], text=c["text"].strip())
        else:
            sep = "" if cur["text"].endswith(" ") or c["text"].startswith(" ") else " "
            cur = dict(start=cur["start"], end=c["end"], text=(cur["text"] + sep + c["text"]).strip())
    if cur:
        segs.append(cur)
    import re
    for s in segs:  # whisper_streaming joins words with "" -> "qo'yingmi?musiqa"; restore the space
        s["text"] = re.sub(r"([.?!,])(?=[^\W\d_])", r"\1 ", s["text"])
    return segs


def compute_stats(ms_list):
    a = np.array(ms_list) if ms_list else np.array([0.0])
    return {"mean_ms": round(float(a.mean()), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "max_ms": round(float(a.max()), 2), "n": len(ms_list)}
