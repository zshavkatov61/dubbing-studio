"""Assemble the dubbed episode: every voiced line (dub_episode_tts.py) goes back to its place on the timeline over the
Demucs background (music + effects), and the result is muxed into the video.
Per line (dub_place.py): resampled to 44.1 kHz; loudness matched to the original voice of that line (+-12 dB); if it
is longer than its window (until the next line starts - dub_episode_tts.py already sized it to fit) it is sped up a
little (up to x1.15, pitch kept), may run 0.3 s into the next line rather than lose its last word, and only beyond
that is cut.
Non-speech sound: Demucs puts laughter, applause, crowd reactions and shouts in the VOICE stem, so the original voice
stem is kept everywhere except where words are spoken (ASR word times +-0.12 s, 40 ms fades) - the original speech
goes, the laughter between and inside the lines stays (2026-12-04: ~110 s of laughter were lost in a comedy show).
The ASR's word times are not exact: the mute runs on while the voice goes on without a dip (dub_gaps.py), and a gap
shorter than 0.6 s is not opened at all (2026-12-22: scraps of the original words, up to -16 dBFS, clicked through the
dub of a calm monologue at every short pause).
Non-verbal lines ("о-о-о", "э-э") and songs (dub_episode_tts.py kept_original) are not voiced: the original sound stays
there, a song with all its words.
The whole mix is kept under -1 dBFS.
The studio's editor (dub_edits.py): --edits lays a person's changes over the lines (a line moved, louder, left as the
original or silent, a line added - dubbed, or left as the original sound of its stretch -, the sound of its take
cut, silenced in places, slower or faster); --editor also
writes what the editor plays - every line as it sits in the mix
(editor/<lang>/clips/<id>.<crc>.flac, 24 kHz) and, in editor/<lang>/placed.json, where each one sits and where the
original voice is muted - so the page mixes the dub itself and a line voiced again is heard in its place at once;
--only places just the named lines and the line before each (its window ends where they start) in seconds, no stems
loaded; --no-outputs leaves the video and the audio files as they are.
Outputs: dub_<lang>.wav (44.1 kHz stereo), dub_<lang>.m4a, <name>.<lang>.mp4 (dubbed audio = track 1, original =
track 2; only when the input has a video stream), <name>.<lang>.srt, mix_<lang>.json (what was stretched / cut / missing).
Usage: dub_mix.py <set dir> <lang> <input media> [--name episode] [--translations translate_<tag>_log.json]
       [--edits edits_<lang>.json] [--editor] [--only L012,L040] [--no-outputs]
(env: envs/dub; ffmpeg from ~/stt_bench/bin)"""
import argparse
import json
import subprocess
import zlib
from pathlib import Path

import dub_edits
import numpy as np
import soundfile as sf
import soxr
from dub_gaps import mute_spans, plausible_end
from dub_place import FF, MAX_SPEED, OVERRUN, outline, place, rms, window_end

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("media", help="the original video / audio file")
ap.add_argument("--name", default="dub")
ap.add_argument("--translations", default="")
ap.add_argument("--max-speed", type=float, default=MAX_SPEED)
ap.add_argument("--overrun", type=float, default=OVERRUN, help="seconds a line may run into the next one before a cut")
ap.add_argument("--keep-nonspeech", type=int, default=1, help="1 = keep laughter / crowd from the original voice stem")
ap.add_argument("--edits", default="", help="edits_<lang>.json of the studio's editor (dub_edits.py)")
ap.add_argument("--editor", action="store_true", help="also write the editor's bed and clips (editor/<lang>/)")
ap.add_argument("--only", default="", help="line ids, comma-separated: only their clips are placed again (--editor)")
ap.add_argument("--no-outputs", action="store_true", help="only the editor's files: the video and audio stay")
args = ap.parse_args()
D = Path(args.set_dir)
ISO3 = {"ru": "rus", "en": "eng", "uz": "uzb", "tr": "tur", "kk": "kaz", "zh": "zho", "ar": "ara", "es": "spa",
        "de": "deu", "fr": "fra", "hi": "hin", "tg": "tgk", "tk": "tuk", "ky": "kir"}
m = json.loads((D / "manifest.json").read_text())
TTS = D / "tts" / args.lang
tts_info = json.loads((TTS / "runs.json").read_text())
TR = Path(args.translations) if args.translations else D / tts_info["translations"]
EDITS = dub_edits.load(args.edits)
ONLY = {i for i in args.only.split(",") if i}
lines, tr = dub_edits.apply(sorted(m["lines"], key=lambda x: x["start"]),
                            {r["id"]: r["text"] for r in json.loads(TR.read_text())["results"] if r["lang"] == args.lang},
                            EDITS)
ED = D / "editor" / args.lang                               # what the studio's editor plays
CLIP_SR = 24000                                             # the takes' own rate: nothing above it to keep
PLACED = json.loads((ED / "placed.json").read_text()) if (ED / "placed.json").exists() else {}

kept = set(tts_info.get("kept_original", []))
kept |= set(tts_info.get("failed", []))                     # not voiced at all: the original line, not silence
kept |= {x["id"] for x in lines if x["mode"] == "original"}  # the editor: the original sound stays
kept -= {x["id"] for x in lines if x["mode"] == "mute" or (x.get("force") and (TTS / f"{x['id']}.wav").exists())}
VOICE = D / "stems/vocals_44k.wav"


def clip_file(i, y, sr):
    """The line as it sits in the mix, for the editor: FLAC at CLIP_SR, named by its content (an unchanged clip keeps
    its name, so nothing is sent or fetched twice) -> (name under editor/<lang>/, its outline). As loud as it is
    before the whole mix is brought under -1 dBFS: the page plays the stems the same way and turns all of it down
    by placed.json's "scale"."""
    c = soxr.resample(y, sr, CLIP_SR, quality="HQ").astype(np.float32)
    pcm = np.clip(np.round(c * 32767), -32768, 32767).astype(np.int16)
    name = f"clips/{i}.{zlib.crc32(pcm.tobytes()):08x}.flac"
    (ED / "clips").mkdir(parents=True, exist_ok=True)
    if not (ED / name).exists():
        sf.write(ED / name, pcm, CLIP_SR, format="FLAC", subtype="PCM_16")
    return name, outline(c, CLIP_SR)


def placed_note(x, y, sr, note):
    name, peaks = clip_file(x["id"], y, sr)
    return dict(file=name, at=round(x["at"], 3), dur=round(len(y) / sr, 3), peaks=peaks, **note)


if ONLY:                                                    # the editor voiced these lines again: their clips only
    SR = sf.info(str(VOICE)).samplerate
    dubbed = sorted((x for x in lines if x["id"] in PLACED.get("lines", {}) or x["id"] in ONLY), key=lambda x: x["at"])
    ONLY |= {a["id"] for a, b in zip(dubbed, dubbed[1:]) if b["id"] in ONLY}  # the line before: until where it may run
    for x in lines:
        if x["id"] not in ONLY:
            continue
        p = TTS / f"{x['id']}.wav"
        if x["id"] in kept or x["mode"] == "mute" or not p.exists():
            PLACED.get("lines", {}).pop(x["id"], None)
            continue
        y, sr_y = sf.read(str(p), dtype="float32", always_2d=True)
        ref = sf.read(str(VOICE), start=int(x["start"] * SR), frames=int(x["dur"] * SR), dtype="float32",
                      always_2d=True)[0].mean(1)
        loud = PLACED.get("typical", 0.0) if x.get("added") else rms(ref)
        y, note = place(y.mean(1), sr_y, SR, window_end(x, lines) - x["at"], loud, dub_edits.tuning(x, EDITS)[0],
                        args.max_speed, args.overrun, dub_edits.shaping(x, EDITS))
        PLACED.setdefault("lines", {})[x["id"]] = placed_note(x, y, SR, note)
    (ED / "placed.json").write_text(json.dumps(PLACED, ensure_ascii=False))
    print(dict(lang=args.lang, placed_again=sorted(ONLY & set(PLACED.get("lines", {})))))
    raise SystemExit(0)

bg, SR = sf.read(str(D / "stems/background_44k.wav"), dtype="float32", always_2d=True)
vo, sr_v = sf.read(str(VOICE), dtype="float32", always_2d=True)
vo = vo.mean(1)
assert sr_v == SR
N = len(bg)
voice = np.zeros(N, np.float32)


MUTES = []                                                # [start, end] s: where the original voice is muted


def speech_gain(kept_lines):
    """1 where the original voice stem may stay (no words), 0 under spoken words; 40 ms ramps at the edges. The words
    of kept_lines (not voiced) are not muted: their original sound runs through without a cut."""
    g = np.ones(N, np.float32)
    words_path = Path(m["source"].get("transcript", ""))
    words_path = words_path if words_path.is_absolute() else Path.home() / "stt_bench" / words_path
    # ... and so does a line the editor added and left as the original (a scream over the end of a dubbed line): the
    # mute of the words around it stops at its edges
    stay = [(x["start"], x["end"]) for x in lines if x["id"] in kept_lines]
    # A line the editor added and dubbed: the voice it was put over goes, like the words under any dubbed line -
    # the recognition has no words there, so nothing muted it (2026-12-29: a word dubbed over a scream was followed
    # by what was left of the scream, 8 dB louder than the word).
    over = [(x["start"], x["end"]) for x in lines if x.get("added") and x["id"] not in kept_lines
            and x["mode"] != "mute" and (TTS / f"{x['id']}.wav").exists()]
    if not words_path.exists():
        spans = [[max(0.0, x["start"] - 0.12), x["end"] + 0.12] for x in m["lines"]   # no word file: the whole lines
                 if x["id"] not in kept_lines] + [[max(0.0, a - 0.12), b + 0.12] for a, b in over]
        for a, b in ((x["start"], x["end"]) for x in lines if x.get("added") and x["id"] in kept_lines):
            spans = [q for s, e in spans for q in ([s, min(e, a)], [max(s, b), e]) if q[1] - q[0] > 0.01]
        for a, b in spans:
            g[int(a * SR):int(b * SR)] = 0
            MUTES.append([a, b])
        return g, "lines"
    words = [(w["start"], plausible_end(w)) for w in json.loads(words_path.read_text())
             if not w.get("song") and not any(a <= (w["start"] + w["end"]) / 2 <= b for a, b in stay)] + over
    merged = mute_spans(words, vo, SR, stay)
    MUTES.extend([round(a, 3), round(b, 3)] for a, b in merged)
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


keep_gain, keep_by = speech_gain(kept) if args.keep_nonspeech else (np.zeros(N, np.float32), "off")
for x in lines:                                           # non-verbal lines: the original voice, not a dub
    if x["id"] in kept and keep_by == "off":              # else speech_gain has left them open
        a, b = int(max(0.0, x["start"] - 0.05) * SR), min(N, int((x["end"] + 0.12) * SR))
        keep_gain[a:b] = 1.0
stats = dict(placed=0, stretched=0, cut=0, missing=[], gain_db=[])
clips = {}                                                # line id -> (the clip in the mix, what was done to it)
# a line the editor added has no original voice to be as loud as: the median line's is taken (kept in placed.json:
# the editor places a line added later without the stems)
levels = [r for x in lines if not x.get("added")
          and (r := rms(vo[int(x["start"] * SR):int(x["start"] * SR) + int(x["dur"] * SR)])) > 1e-4] \
    if args.editor or any(x.get("added") for x in lines) else []
typical = float(np.median(levels)) if levels else 0.0
for x in lines:
    p = TTS / f"{x['id']}.wav"
    if x["id"] in kept or x["mode"] == "mute":
        continue
    if not p.exists():
        if tr.get(x["id"]):                               # translated but not voiced
            stats["missing"].append(x["id"])
        continue
    y, sr_y = sf.read(str(p), dtype="float32", always_2d=True)
    a = int(x["start"] * SR)
    loud = typical if x.get("added") else rms(vo[a:a + int(x["dur"] * SR)])
    y, note = place(y.mean(1), sr_y, SR, window_end(x, lines) - x["at"], loud, dub_edits.tuning(x, EDITS)[0],
                    args.max_speed, args.overrun, dub_edits.shaping(x, EDITS))
    stats["stretched"] += note["speed"] != 1.0
    if note["cut_s"]:
        stats.setdefault("cut_s", []).append(note["cut_s"])
        stats["cut"] += 1
    if note["gain_db"] is not None:
        stats["gain_db"].append(note["gain_db"])
    a = int(x["at"] * SR)
    seg = y[:max(0, N - a)]
    voice[a:a + len(seg)] += seg
    stats["placed"] += 1
    if args.editor:
        clips[x["id"]] = (x, seg, note)
kept_s = float(np.sum(keep_gain > 0.5) / SR)
rest = vo[:N] * keep_gain                                 # laughter, applause, crowd from the original voice stem
voice += rest
mix = bg + voice[:, None]
peak = float(np.max(np.abs(mix))) or 1.0
scale = 0.89 / peak if peak > 0.89 else 1.0
if scale != 1.0:
    mix *= scale
run = lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True)  # noqa: E731
if args.editor:                                           # each line as it sits in the mix, for the editor's own mix
    ED.mkdir(parents=True, exist_ok=True)
    PLACED = dict(scale=scale, typical=typical, mutes=MUTES,
                  lines={i: placed_note(x, seg, SR, note) for i, (x, seg, note) in clips.items()})
    (ED / "placed.json").write_text(json.dumps(PLACED, ensure_ascii=False))
    used = {v["file"] for v in PLACED["lines"].values()}
    for f in (ED / "clips").glob("*.flac"):               # clips of takes no longer in the mix
        if f"clips/{f.name}" not in used:
            f.unlink()
if args.no_outputs:
    print(dict(lang=args.lang, placed=stats["placed"], editor=str(ED)))
    raise SystemExit(0)
out_wav = D / f"dub_{args.lang}.wav"
sf.write(out_wav, mix, SR, subtype="PCM_16")
sf.write(D / f"voice_{args.lang}.wav", voice, SR, subtype="PCM_16")


def srt_time(t):
    h, r = divmod(t, 3600)
    mi, s = divmod(r, 60)
    return f"{int(h):02d}:{int(mi):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


srt = D / f"{args.name}.{args.lang}.srt"
shown = [x for x in lines if tr.get(x["id"]) and x["mode"] != "mute"]
srt.write_text("\n".join(f"{k + 1}\n{srt_time(x['at'])} --> {srt_time(x['until'])}\n{tr[x['id']]}\n"
                         for k, x in enumerate(shown)), encoding="utf-8")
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
            stretched=int(stats["stretched"]), cut=stats["cut"], cut_s=stats.get("cut_s", []), missing=stats["missing"],
            kept_original=sorted(kept),
            nonspeech_kept=keep_by, original_voice_stem_kept_s=round(kept_s, 1),
            median_gain_db=float(np.median(stats["gain_db"])) if stats["gain_db"] else None,
            peak_scaled=peak > 0.89, outputs=[p.name for p in (out_wav, D / f"dub_{args.lang}.m4a", srt, out_mp4) if p])
(D / f"mix_{args.lang}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print(info)
