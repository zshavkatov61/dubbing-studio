"""Assemble the dubbed episode: every voiced line (dub_episode_tts.py) goes back to its place on the timeline over the
Demucs background (music + effects), and the result is muxed into the video.
Per line: resampled to 44.1 kHz; loudness matched to the original voice of that line (+-12 dB); if it is longer than
its window (until the next line starts - dub_episode_tts.py already sized it to fit) it is sped up a little (up to
x1.15, pitch kept), may run 0.3 s into the next line rather than lose its last word, and only beyond that is cut.
Non-speech sound: Demucs puts laughter, applause, crowd reactions and shouts in the VOICE stem, so the original voice
stem is kept everywhere except where words are spoken (ASR word times +-0.12 s, 40 ms fades) - the original speech
goes, the laughter between and inside the lines stays (2026-12-04: ~110 s of laughter were lost in a comedy show).
The ASR's word times are not exact: the mute runs on while the voice goes on without a dip (dub_gaps.py), and a gap
shorter than 0.6 s is not opened at all (2026-12-22: scraps of the original words, up to -16 dBFS, clicked through the
dub of a calm monologue at every short pause).
Non-verbal lines ("о-о-о", "э-э") and songs (dub_episode_tts.py kept_original) are not voiced: the original sound stays
there, a song with all its words.
The whole mix is kept under -1 dBFS.
Outputs: dub_<lang>.wav (44.1 kHz stereo), dub_<lang>.m4a, <name>.<lang>.mp4 (dubbed audio = track 1, original =
track 2; only when the input has a video stream), <name>.<lang>.srt, mix_<lang>.json (what was stretched / cut / missing).
Usage: dub_mix.py <set dir> <lang> <input media> [--name episode] [--translations translate_<tag>_log.json]
(env: envs/dub; ffmpeg from ~/stt_bench/bin)"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from dub_gaps import mute_spans, plausible_end

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("media", help="the original video / audio file")
ap.add_argument("--name", default="dub")
ap.add_argument("--translations", default="")
ap.add_argument("--max-speed", type=float, default=1.15)
ap.add_argument("--overrun", type=float, default=0.3, help="seconds a line may run into the next one before a cut")
ap.add_argument("--keep-nonspeech", type=int, default=1, help="1 = keep laughter / crowd from the original voice stem")
args = ap.parse_args()
D = Path(args.set_dir)
FF = str(Path.home() / "stt_bench/bin/ffmpeg")
ISO3 = {"ru": "rus", "en": "eng", "uz": "uzb", "tr": "tur", "kk": "kaz", "zh": "zho", "ar": "ara", "es": "spa",
        "de": "deu", "fr": "fra", "hi": "hin", "tg": "tgk", "tk": "tuk", "ky": "kir"}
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


def speech_gain(kept_lines):
    """1 where the original voice stem may stay (no words), 0 under spoken words; 40 ms ramps at the edges. The words
    of kept_lines (not voiced) are not muted: their original sound runs through without a cut."""
    g = np.ones(N, np.float32)
    words_path = Path(m["source"].get("transcript", ""))
    words_path = words_path if words_path.is_absolute() else Path.home() / "stt_bench" / words_path
    if not words_path.exists():
        for x in m["lines"]:                              # no word file: mute the whole lines
            if x["id"] in kept_lines:
                continue
            g[int(max(0, x["start"] - 0.12) * SR):int((x["end"] + 0.12) * SR)] = 0
        return g, "lines"
    stay = [(x["start"], x["end"]) for x in m["lines"] if x["id"] in kept_lines]
    words = [(w["start"], plausible_end(w)) for w in json.loads(words_path.read_text())
             if not w.get("song") and not any(a <= (w["start"] + w["end"]) / 2 <= b for a, b in stay)]
    merged = mute_spans(words, vo, SR, stay)
    ramp = int(0.04 * SR)
    for a, b in merged:
        i, j = int(a * SR), min(N, int(b * SR))
        if j <= i:
            continue
        g[i:j] = 0
        r0 = max(0, i - ramp)
        g[r0:i] = np.minimum(g[r0:i], np.linspace(1, 0, i - r0, dtype=np.float32))
        r1 = min(N, j + ramp)
        g[j:r1] = np.minimum(g[j:r1], np.linspace(0, 1, r1 - j, dtype=np.float32))
    return g, "words"


def speed_up(y, rate):
    """Faster at the same pitch, by ffmpeg's atempo (it overlaps whole pieces of the waveform). librosa's
    time_stretch is a phase vocoder: it smears a voice into a metallic echo even at x1.05 (2026-12-22)."""
    raw = subprocess.run([FF, "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                          "-af", f"atempo={rate:.5f}", "-f", "f32le", "-"],
                         input=y.astype(np.float32).tobytes(), check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def trim_edges(y, thr=10 ** (-50 / 20), keep=0.02):
    """Drop silence at both ends (below -50 dBFS, 20 ms kept): the dub starts when the line starts and does not
    spend its window on padding. Soft onsets are far above -50 dB, so no sound is cut."""
    loud = np.flatnonzero(np.abs(y) > thr)
    if not len(loud):
        return y
    k = int(keep * SR)
    return y[max(0, loud[0] - k):min(len(y), loud[-1] + 1 + k)]


kept = set(tts_info.get("kept_original", []))
kept |= set(tts_info.get("failed", []))                     # not voiced at all: the original line, not silence
keep_gain, keep_by = speech_gain(kept) if args.keep_nonspeech else (np.zeros(N, np.float32), "off")
for x in m["lines"]:                                      # non-verbal lines: the original voice, not a dub
    if x["id"] in kept and keep_by == "off":              # else speech_gain has left them open
        a, b = int(max(0.0, x["start"] - 0.05) * SR), min(N, int((x["end"] + 0.12) * SR))
        keep_gain[a:b] = 1.0
lines = sorted(m["lines"], key=lambda x: x["start"])
starts = [x["start"] for x in lines]
stats = dict(placed=0, stretched=0, cut=0, missing=[], gain_db=[])
for i, x in enumerate(lines):
    p = TTS / f"{x['id']}.wav"
    if x["id"] in kept:
        continue
    if not p.exists():
        if tr.get(x["id"]):                               # translated but not voiced
            stats["missing"].append(x["id"])
        continue
    y, sr_y = sf.read(str(p), dtype="float32", always_2d=True)
    y = y.mean(1)
    y = soxr.resample(y, sr_y, SR, quality="VHQ").astype(np.float32)  # resample_poly's short filter left a mirror image
                                                          # of the voice's top at 12.5-14 kHz (2026-12-22)
    y = trim_edges(y)                                     # OmniVoice pads 0.1 s of silence on each side
    nxt = next((s for s in starts[i + 1:] if s > x["start"] + 0.05), x["end"] + 10)
    win_end = max(x["end"], nxt - 0.05)                  # dub_episode_tts.py sized the line to end before this
    win = int((win_end - x["start"]) * SR)
    if len(y) > win * 1.02:
        rate = min(args.max_speed, len(y) / win)
        y = speed_up(y, rate)
        stats["stretched"] += 1
    limit = win + int(args.overrun * SR)                 # rather run a little into the next line than lose a word
    if len(y) > limit:
        stats.setdefault("cut_s", []).append(round((len(y) - limit) / SR, 2))
        y = y[:limit]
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
kept_s = float(np.sum(keep_gain > 0.5) / SR)
voice += vo[:N] * keep_gain                               # laughter, applause, crowd from the original voice stem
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
            stretched=stats["stretched"], cut=stats["cut"], cut_s=stats.get("cut_s", []), missing=stats["missing"],
            kept_original=sorted(kept),
            nonspeech_kept=keep_by, original_voice_stem_kept_s=round(kept_s, 1),
            median_gain_db=float(np.median(stats["gain_db"])) if stats["gain_db"] else None,
            peak_scaled=peak > 0.89, outputs=[p.name for p in (out_wav, D / f"dub_{args.lang}.m4a", srt, out_mp4) if p])
(D / f"mix_{args.lang}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print(info)
