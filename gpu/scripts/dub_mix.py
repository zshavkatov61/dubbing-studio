"""Assemble the dubbed episode: every voiced line (dub_episode_tts.py) goes back to its place on the timeline over the
Demucs background (music + effects), and the result is muxed into the video.
Per line: resampled to 44.1 kHz; loudness matched to the original voice of that line (+-12 dB); if it is longer than
its window (until the next line starts, at most 0.8 s past its own end) it is sped up (up to x1.3, pitch kept), and
what is still too long is cut with a fade. The whole mix is kept under -1 dBFS.
Outputs: dub_<lang>.wav (44.1 kHz stereo), dub_<lang>.m4a, <name>.<lang>.mp4 (dubbed audio = track 1, original =
track 2; only when the input has a video stream), <name>.<lang>.srt, mix_<lang>.json (what was stretched / cut / missing).
Usage: dub_mix.py <set dir> <lang> <input media> [--name episode] [--translations translate_<tag>_log.json]
(env: envs/dub; ffmpeg from ~/stt_bench/bin)"""
import argparse
import json
import subprocess
from math import gcd
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("media", help="the original video / audio file")
ap.add_argument("--name", default="dub")
ap.add_argument("--translations", default="")
ap.add_argument("--max-speed", type=float, default=1.3)
args = ap.parse_args()
D = Path(args.set_dir)
FF = str(Path.home() / "stt_bench/bin/ffmpeg")
ISO3 = {"ru": "rus", "en": "eng", "uz": "uzb", "tr": "tur", "kk": "kaz", "zh": "zho", "ar": "ara", "es": "spa",
        "de": "deu", "fr": "fra", "hi": "hin"}
m = json.loads((D / "manifest.json").read_text())
TTS = D / "tts" / args.lang
tts_info = json.loads((TTS / "runs.json").read_text())
TR = Path(args.translations) if args.translations else D / tts_info["translations"]
tr = {r["id"]: r["text"] for r in json.loads(TR.read_text())["results"] if r["lang"] == args.lang}

bg, SR = sf.read(str(D / "stems/background_44k.wav"), dtype="float32", always_2d=True)
vo, sr_v = sf.read(str(D / "stems/vocals_44k.wav"), dtype="float32", always_2d=True)
vo = vo.mean(1)
assert sr_v == SR
N = len(bg)
voice = np.zeros(N, np.float32)
lines = sorted(m["lines"], key=lambda x: x["start"])
starts = [x["start"] for x in lines]
stats = dict(placed=0, stretched=0, cut=0, missing=[], gain_db=[])
for i, x in enumerate(lines):
    p = TTS / f"{x['id']}.wav"
    if not p.exists():
        if tr.get(x["id"]):                               # translated but not voiced
            stats["missing"].append(x["id"])
        continue
    y, sr_y = sf.read(str(p), dtype="float32", always_2d=True)
    y = y.mean(1)
    g = gcd(SR, sr_y)
    y = resample_poly(y, SR // g, sr_y // g).astype(np.float32)
    nxt = next((s for s in starts[i + 1:] if s > x["start"] + 0.05), x["end"] + 10)
    win_end = max(x["end"], min(nxt - 0.05, x["end"] + 0.8))
    win = int((win_end - x["start"]) * SR)
    if len(y) > win * 1.02:
        rate = min(args.max_speed, len(y) / win)
        y = librosa.effects.time_stretch(y, rate=rate).astype(np.float32)
        stats["stretched"] += 1
    if len(y) > win:
        y = y[:win]
        f = min(len(y), int(0.08 * SR))
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        stats["cut"] += 1
    a = int(x["start"] * SR)
    ref = vo[a:a + int(x["dur"] * SR)]
    r_ref = float(np.sqrt(np.mean(ref ** 2))) if len(ref) else 0.0
    r_y = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    if r_ref > 1e-4 and r_y > 1e-4:
        gdb = float(np.clip(20 * np.log10(r_ref / r_y), -12, 12))
        y *= 10 ** (gdb / 20)
        stats["gain_db"].append(round(gdb, 1))
    f = min(len(y), int(0.01 * SR))
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
    seg = y[:max(0, N - a)]
    voice[a:a + len(seg)] += seg
    stats["placed"] += 1
mix = bg + voice[:, None]
peak = float(np.max(np.abs(mix))) or 1.0
if peak > 0.89:
    mix *= 0.89 / peak
out_wav = D / f"dub_{args.lang}.wav"
sf.write(out_wav, mix, SR, subtype="PCM_16")
sf.write(D / f"voice_{args.lang}.wav", voice, SR, subtype="PCM_16")


def srt_time(t):
    h, r = divmod(t, 3600)
    mi, s = divmod(r, 60)
    return f"{int(h):02d}:{int(mi):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


srt = D / f"{args.name}.{args.lang}.srt"
srt.write_text("\n".join(f"{k + 1}\n{srt_time(x['start'])} --> {srt_time(x['end'])}\n{tr[x['id']]}\n"
                         for k, x in enumerate(x for x in lines if tr.get(x["id"]))), encoding="utf-8")
run = lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: E731
run([FF, "-y", "-loglevel", "error", "-i", str(out_wav), "-c:a", "aac", "-b:a", "192k", str(D / f"dub_{args.lang}.m4a")])
probe = subprocess.run([FF, "-i", args.media], capture_output=True, text=True).stderr
has_video = "Video:" in probe and "attached pic" not in probe.split("Video:", 1)[1][:200]
out_mp4 = None
if has_video:
    out_mp4 = D / f"{args.name}.{args.lang}.mp4"
    lang3 = ISO3.get(args.lang, "und")
    run([FF, "-y", "-loglevel", "error", "-i", args.media, "-i", str(out_wav), "-map", "0:v:0", "-map", "1:a:0",
         "-map", "0:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-metadata:s:a:0", f"language={lang3}",
         "-metadata:s:a:0", f"title=Dub {args.lang}", "-metadata:s:a:1", "title=Original",
         "-metadata:s:a:1", f"language={ISO3.get(m.get('lang', ''), 'und')}", "-disposition:a:0", "default",
         "-disposition:a:1", "0", "-movflags", "+faststart", str(out_mp4)])
info = dict(lang=args.lang, lines=len([x for x in lines if tr.get(x["id"])]), placed=stats["placed"],
            stretched=stats["stretched"], cut=stats["cut"], missing=stats["missing"],
            median_gain_db=float(np.median(stats["gain_db"])) if stats["gain_db"] else None,
            peak_scaled=peak > 0.89, outputs=[p.name for p in (out_wav, D / f"dub_{args.lang}.m4a", srt, out_mp4) if p])
(D / f"mix_{args.lang}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print(info)
