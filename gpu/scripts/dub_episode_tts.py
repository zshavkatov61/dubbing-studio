"""Voice every translated line of an episode with OmniVoice, and check every line by ear (Whisper).

Reference (whose voice and emotion is cloned): the line's own Demucs voice stem when the line is >= --min-ref s and
clean enough; otherwise one of the speaker's cleanest lines (2.5-10 s, the most voice over background - in a comedy
show many lines carry laughter / crowd, and the model clones that noise along with the voice).
Duration: the original slot, but a line whose text needs more time than the slot (syllables / speaking rate) gets
it, up to the start of the next line - squeezing a long text into a short slot makes the model swallow words.
Reference clips get 0.15 s of silence before and 0.3 s after: cut tight from the episode they end in the middle of a
sound, the model continues that sound and the first word is lost or garbled (2026-12-05, A/B on 6 lines x 3 seeds:
first word right 5/18 -> 15/18; "Эй, а парням" came out "А парням", "Мы пришли" as "Том, мы пришли").
OmniVoice fades the first and last 0.1 s of its output in/out - with speech starting at once that eats the first
syllable; here the fades are 10 ms (clicks only).
Check: Whisper large-v3-turbo transcribes each generated line (Uzbek: Ovoz via asr_check_server.py in envs/hf5 -
Whisper does not know Uzbek); CER against the text, and the first and the last word must be heard (a short first word
lost changes CER by a few % only). A take that fails is generated again (another
reference, more time if the gap allows, a new seed) and the best take is kept.
Timing (2026-12-08, user listening: short lines swallowed their end - "Охотник со..." in 0.8 s): every take gets the
time the text needs at OmniVoice's own rate plus 15 % (30 % for lines under 1.5 s), up to the start of the next line
plus the 0.3 s the mix lets a line run into the next one. A take whose last word Whisper hears cut off ("...") or
short words not fully heard counts as a lost edge.
Accent: cloning from the original (another language) can carry its accent. Each take's Whisper language-ID log-
probability of the SOURCE language is kept; above ACCENT_LOG10 the take is "foreign-sounding" and another reference /
seed is tried (2026-12-08, an English anime episode: 10 of 38 OmniVoice lines above -2.0, mostly short shouts,
vs 5 of 38 for a native-pronunciation TTS; the user heard the accent in those and in one line at -1.6).
Pitch (2026-12-23, user listening: "the voice of heroes chirps"; 2026-12-24: "the tone changed sharply", "thin at
first, as if not her voice, then clear"): the clone does not keep the pitch of its reference - every third take was
15 % and more below the original line, a cry came out at 500-590 Hz, and many takes begin high and go on at the right
pitch. Each line has a pitch to be at (dub_pitch.wanted: the original line's, within 0.75-1.35 of the character's
speaking pitch); a take further than 12 % from it is moved there (PSOLA, the timbre kept, 1.3x at most), a stretch of
it outside the line's band is brought back, and a take out of reach is voiced again from the other references - the
closest clear take wins.
Voices that are not the character's (2026-12-24): a line the voice-over reader says ("read", the cast step) is voiced
from the character's other lines or in a voice made from a description; a line on the phone (the original has no
lows there) from the character's full lines, and the take is cut to the phone's band.
Songs (the cast step marks sung phrases): not voiced, the mix keeps the original.
Non-verbal lines (only "о-о-о", "э-э", "ах", ... in the translation): not voiced - the mix keeps the original sound
there (TTS reads them as letters and Whisper hallucinates on them).
2026-12-04, comedy episode: short lines from one noisy speaker reference had CER 0.55 (44 of 65 unclear).
Resumable: lines already voiced and checked are kept; lines voiced by an older version (no check) are checked first
and redone only if unclear.
Usage: dub_episode_tts.py <set dir> <lang> [--translations translate_<tag>_log.json] [--limit N]   (env: envs/omnivoice)
-> <set>/tts/<lang>/<Lxxx>.wav (24 kHz) + <set>/tts/<lang>/runs.json (per line: reference, duration, CER, attempts)"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dub_pitch import (OFF, SHIFT, THIN_DB, halves, jump, lows_db, on_phone, quarters, repitch,  # noqa: E402
                       thin_lines, voice_pitch, wanted)
from dub_text import RATE, same_name, units  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("--translations", default="", help="translate_<tag>_log.json (default: the newest one in the set)")
ap.add_argument("--min-ref", type=float, default=2.0, help="shorter lines are voiced from a speaker reference")
ap.add_argument("--max-cer", type=float, default=0.15, help="a take less clear than this is generated again")
ap.add_argument("--attempts", type=int, default=4, help="takes per line at most (+2 for lines under 1.5 s)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--check-python", default="", help="Uzbek (envs/hf5, Ovoz), Kyrgyz, Tajik, Turkmen (envs/hf4, GigaAM): checked by asr_check_server.py")
ap.add_argument("--voiceprint-python", default="",
                help="Python of envs/nemotron: one voice per character (voiceprint_server.py, the consistency pass)")
args = ap.parse_args()
D = Path(args.set_dir)
m = json.loads((D / "manifest.json").read_text())
TR = Path(args.translations) if args.translations else max(D.glob("translate_*_log.json"), key=lambda p: p.stat().st_mtime)
tr = {r["id"]: r["text"] for r in json.loads(TR.read_text())["results"] if r["lang"] == args.lang and r.get("text")}
OUT = D / "tts" / args.lang
OUT.mkdir(parents=True, exist_ok=True)
voc, SR_IN = sf.read(str(D / "stems/vocals_16k.wav"), dtype="float32")
mix_path = Path(m["source"].get("audio", "")) / "audio_16k.wav"
if not mix_path.exists():
    mix_path = D.parent / "content" / "audio_16k.wav"
mix = sf.read(str(mix_path), dtype="float32")[0] if mix_path.exists() else None
src_key = "text_src" if "text_src" in m["lines"][0] else "text_uz"
lines = sorted(m["lines"], key=lambda x: x["start"])


def span(x, pad=(0.05, 0.1)):
    return int(max(0.0, x["start"] - pad[0]) * SR_IN), int((x["end"] + pad[1]) * SR_IN)


# References are cut from the 44.1 kHz stem, line by line (hours of it do not go into RAM). 2026-12-22, the same lines
# and seeds: cloned from the 16 kHz stem the voice had nothing above 8-10 kHz (10-12 kHz at -59 dB of the whole, the
# original -21) and sounded muffled next to other dubs; from the full stem -23 dB, as clear to Whisper.
REF_WAV = D / "stems/vocals_44k.wav"
REF_WAV = REF_WAV if REF_WAV.exists() else D / "stems/vocals_16k.wav"
SR_REF = sf.info(str(REF_WAV)).samplerate


def clip(x, lead=0.15, tail=0.3, fade=0.01, pad=(0.05, 0.1)):
    """The line's voice as a reference: silence before and after, 10 ms fades at the cut points."""
    a, b = int(max(0.0, x["start"] - pad[0]) * SR_REF), int((x["end"] + pad[1]) * SR_REF)
    y = sf.read(str(REF_WAV), start=a, frames=b - a, dtype="float32", always_2d=True)[0].mean(1)
    f = min(len(y) // 2, int(fade * SR_REF))
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return np.concatenate([np.zeros(int(lead * SR_REF), np.float32), y, np.zeros(int(tail * SR_REF), np.float32)])


# Non-verbal: the line is only held sounds ("о-о-о", "ну-у-у", "ха-ха") and interjections ("э", "хм", "ах", "ой") -
# the original sound is kept instead. A lone "а" / "и" / "я" is a word ("А?", "И я!"), so it is voiced.
INTERJ = re.compile(r"^(?:э+|м+|хм+|ах|ох|эх|ух|ой|ай|oh+|ah+|uh+|um+|hm+)$")
HELD = re.compile(r"^(?:[аоуэыеияюaeiouy]+|ну|ха|хе|хи|ho|ha|he)$")
# the ORIGINAL line is only interjections ("oh, oh!", "Ugh...", "Ха-ха"): keep its own sound, even when the
# translation made words of it (2026-12-08: "oh, oh!" -> "Oh, oh, yo'q, yo'q... oh-oh..." voiced badly; the user:
# such lines can be skipped). Letters repeated are folded first (ohhh -> oh, hmmm -> hm, oops -> ops).
SRC_INTERJ = re.compile(r"^(?:o|oh|ah|a|uh|um|hm|m|mhm|huh|ha|hah|heh|he|ho|hoh|ugh|argh|gah|whoa|wow|ow|ouch|ops|eh|er|"
                        r"erm|aw|phew|pf|pft|tsk|sh|oy|voy|vay|vah|uf|obo|e|ey|hey|о|ох|ах|ух|эх|э|ой|ай|ого|ха|хе|хм|м|"
                        r"вау|фу|эй|ау)$")


def non_verbal_src(text):
    tokens = [re.sub(r"(.)\1+", r"\1", p) for t in re.findall(r"\w+(?:-\w+)*", text.lower().replace("ё", "е"))
              for p in t.split("-")]
    return bool(tokens) and all(SRC_INTERJ.match(t) for t in tokens)


def non_verbal(text):
    tokens = re.findall(r"\w+(?:-\w+)*", text.lower().replace("ё", "е"))

    def vocal(t):
        parts = t.split("-")
        return (len(parts) > 1 and all(HELD.match(x) or INTERJ.match(x) for x in parts)) or bool(INTERJ.match(t))

    return bool(tokens) and all(vocal(t) for t in tokens)


def snr_db(x):
    """Voice over background in the line (Demucs voice stem vs the rest of the mix)."""
    a, b = span(x)
    v = voc[a:b]
    if mix is None or not len(v):
        return 0.0
    bg = mix[a:a + len(v)] - v[: len(mix[a:a + len(v)])]
    return float(10 * np.log10((np.mean(v**2) + 1e-9) / (np.mean(bg**2) + 1e-9)))


# speaker references: a pool of their cleanest lines of 2.5-10 s (most voice over background, longer is better up to
# 8 s); each line then takes the 3 whose emotion is closest to its own - the clone copies the reference's delivery
# (2026-12-08: a calm question cloned from an urgent shout came out shouted; "Stop!" (angry) from a happy line).
# References are pooled per CHARACTER, not per diarization label: the cast step (roles.json) names who each label is,
# and labels of the same character share one pool, so the character keeps one voice (2026-12-08: the dragon was split
# over four labels and dubbed in different voices). With voiceprints.json (dub_voiceprints.py) a line whose own voice
# is far from its character's (a distorted roar, a line the diarization gave the wrong label) is never a reference.
REF_POOL = 6
VOICE_TYPICAL = 0.5      # CAM++ cosine to the character's mean voice: below this a line is not its voice reference
ROLES = json.loads((D / "roles.json").read_text()) if (D / "roles.json").exists() else {}


def character(spk):
    role = ROLES.get(spk) or ROLES.get(spk.rstrip("?")) or ""
    name = role.split(",")[0].strip().lower()
    return name or spk.rstrip("?")


CHAR = {x["id"]: character(x["speaker"]) for x in lines}
GENDER = {character(k): g for k, v in ROLES.items() for g in ("man", "woman") if v.strip().endswith(f", a {g}")}
# A voice-over reader (the cast step marks her phrases, "read"): one woman says the translation of everybody whose own
# language is another - the men too, and the heroine when she speaks that language. Her voice is nobody's: a line she
# reads is voiced in its character's own voice from his other lines, never from itself; a character she reads all of
# gets a voice made from a description ("male_voice" / "female_voice" of the cast step), except one woman, who keeps
# the reader's (2026-12-24, "Rangsiz gullar": the Istanbul scenes, 61 phrases of 8 characters in one voice).
_cast = json.loads((D / "line_cast.json").read_text()) if (D / "line_cast.json").exists() else {}
MADE = {character(k): (g, age) for g, key in (("man", "male_voice"), ("woman", "female_voice"))
        for k, age in sorted((_cast.get(key) or {}).items())}
READ = {x["id"] for x in lines if x.get("read")}
READ -= {i for i in READ if CHAR[i] not in MADE                    # she has no other voice: the reader's is hers
         and not any(CHAR[x["id"]] == CHAR[i] and x["id"] not in READ and not x.get("song") for x in lines)}


def line_pitch(x):
    a, b = span(x)
    return voice_pitch(voc[a:b], SR_IN)


PITCH = {x["id"]: line_pitch(x) for x in lines if x["id"] in tr}
# A voice on the phone (dub_pitch.thin_lines): the programme cuts its lows and highs. Such a line is voiced from the
# character's full lines when he has them - a clone of the cut voice is thin in one take and full in the next - and
# the take is cut the same way.
PHONE = thin_lines([(x["id"], CHAR[x["id"]], x["start"], lows_db(voc[slice(*span(x))], SR_IN), PITCH.get(x["id"]))
                    for x in lines if x["id"] in tr and not x.get("song")])
FULL = {CHAR[x["id"]] for x in lines if x["id"] not in PHONE and x["id"] not in READ and not x.get("song")
        and 2.5 <= x["dur"] <= 10.0}                                 # they have a full voice to be cloned from


def thin(x):
    """A line on the phone of a character who has full lines: never a reference."""
    return x["id"] in PHONE and CHAR[x["id"]] in FULL


VP = {k: np.array(v) for k, v in json.loads((D / "voiceprints.json").read_text()).items()} \
    if (D / "voiceprints.json").exists() else {}
CENTRE = {}
for c in set(CHAR.values()):
    es = [VP[x["id"]] for x in lines if CHAR[x["id"]] == c and x["id"] in VP and not x.get("song")
          and x["id"] not in READ and not thin(x)]
    if len(es) >= 2:
        v = np.mean(es, 0)
        CENTRE[c] = v / np.linalg.norm(v)


def typical(x):
    """The line's own voice is its character's (True when it cannot be measured)."""
    if x["id"] in READ or thin(x):
        return False
    return own_voice(x)


def own_voice(x):
    """The line's fingerprint is its character's (True when it cannot be measured)."""
    c = CENTRE.get(CHAR[x["id"]])
    return c is None or x["id"] not in VP or float(VP[x["id"]] @ c) >= VOICE_TYPICAL


REFS = {}
for c in sorted(set(CHAR.values())):
    mine = [x for x in lines if CHAR[x["id"]] == c and not x.get("song")]
    mine = [x for x in mine if x["id"] not in READ] or mine
    mine = [x for x in mine if not thin(x)] or mine
    if not mine:
        continue
    xs = [x for x in mine if 2.5 <= x["dur"] <= 10.0 and typical(x)] or [x for x in mine if 2.5 <= x["dur"] <= 10.0]
    if not xs:
        xs = sorted(mine, key=lambda x: (not typical(x), -x["dur"]))[:1]
    ranked = sorted(xs, key=lambda x: -(snr_db(x) + 2.0 * min(x["dur"], 8.0)))[:REF_POOL]
    slug = re.sub(r"[^a-z0-9]+", "_", c)[:40].strip("_") or "spk"
    REFS[c] = []
    for n, x in enumerate(ranked):
        p = OUT.parent / "refs" / f"{slug}_{n}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, clip(x), SR_REF)
        REFS[c].append((str(p), x[src_key], x["id"]))


# Voices made from a description, one for all the character's lines: a clone would be the woman who reads him again
# (2026-12-23: a bearded man at 233 Hz, in the hand-made dub 133).
MADE_HZ = {"man": (125, 110, 140), "woman": (215, 235, 195)}  # the first, second, third such voice

OVERRUN = 0.3            # s a line may run into the next one (dub_mix.py --overrun)
ACCENT_LOG10 = -2.0      # Whisper LID log10 p(source language) above this: the take sounds foreign


LINE_BY_ID = {x["id"]: x for x in lines}
EMOTION_MATCH = 0.5      # emotion2vec cosine: a speaker reference this close carries the line's delivery
SHORT_REF = 0.6          # s: the shortest own line used as its reference when no speaker reference matches


def emotion_sim(a, b):
    """Cosine of two lines' emotion2vec class probabilities (1 = the same delivery)."""
    pa, pb = a.get("emotion_probs") or {}, b.get("emotion_probs") or {}
    keys = sorted(set(pa) | set(pb))
    va, vb = np.array([pa.get(k, 0.0) for k in keys]), np.array([pb.get(k, 0.0) for k in keys])
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))


def natural_s(text):
    """How long the text takes at OmniVoice's own speaking rate (no rate known: None)."""
    u = units(text, args.lang)
    return u / RATE[args.lang] if u and args.lang in RATE else None


SILENT_DB = -45.0  # the line's loudest 0.2 s on the voice stem below this: nobody speaks there


def stem_peak_db(x):
    """Loudest 0.2 s of the line on the voice stem, dB. 2026-12-10, S3E3 0:43: Cohere wrote "Thank you." where the
    voice stem is at -59 dB (lines are -38 dB and louder in all 10 jobs); it was voiced over silence."""
    seg = voc[int(x["start"] * SR_IN):int(x["end"] * SR_IN)]
    n = max(1, int(0.2 * SR_IN))
    k = len(seg) // n
    if k == 0:
        return -120.0
    return max(10 * np.log10(np.mean(seg[i * n:(i + 1) * n] ** 2) + 1e-12) for i in range(k))


def median_hz(ids):
    hz = [PITCH[i] for i in ids if PITCH.get(i)]
    return float(np.median(hz)) if hz else None


SPOKEN = [x["id"] for x in lines if not x.get("song")]
ORIGINAL = {c: median_hz(i for i in SPOKEN if CHAR[i] == c) for c in set(CHAR.values())}  # as the programme voices him
USUAL = {c: hz for c in set(CHAR.values()) if c not in MADE     # his own speaking pitch; a made voice: set with it
         and (hz := median_hz(i for i in SPOKEN if CHAR[i] == c and i not in READ))}
READER_HZ = median_hz(READ)


def want(i):
    """(the pitch the line's take should have, how far from it is fine); (None, _): nothing to go by."""
    c = CHAR[i]
    usual, hz = USUAL.get(c), PITCH.get(i)
    if i in READ or c in MADE:                                       # the original voice is not his: only its rise
        level = READER_HZ if i in READ and READER_HZ else ORIGINAL.get(c)   # and fall against her usual pitch count
        rise = min(1.25, max(0.85, hz / level)) if hz and level else 1.0
        return (usual * rise if usual else None), OFF
    if hz and usual and (i in PHONE or own_voice(LINE_BY_ID[i])):    # a cut voice has another fingerprint
        return wanted(hz, usual, GENDER.get(c)), OFF
    # a whisper, a word of 0.3 s, another voice over his (a man measured at 229 Hz): his speaking pitch, loosely
    return (wanted(None, usual, GENDER.get(c)) if usual else None), 1.2


def original_voice(i):
    """The original line's voice if it is the character's own (not the reader's, not a made character's), else None."""
    a, b = span(LINE_BY_ID[i])
    return None if i in READ or CHAR[i] in MADE else voc[a:b]


def band(i, level):
    """(lowest, highest) pitch a take of line i at `level` may be at in any of its stretches: a quarter above and a
    fifth below it, wider where the original line itself goes further (a question rises) - up to 1.4x and down to
    0.7x; a quarter of the original measured an octave off does not count."""
    own, hz = original_voice(i), PITCH.get(i)
    rel = [p / hz for p in quarters(own, SR_IN) if p and 0.6 <= p / hz <= 1.6] if own is not None and hz else []
    return level * max(0.7, min([0.8, *rel])), level * min(1.4, max([1.25, *rel]))


def fit(i, y):
    """The take at the pitch its line asks for -> (audio, the step taken, what is left beyond it in octaves, 0 = fine).
    A take within the tolerance stays as it is; another is moved by SHIFT at most, and a stretch of it far from the
    rest (the model often begins a line high and goes on at the right pitch) is brought to the line's band. What is
    left also counts a take whose two halves are still at different pitches where the original's are not, and a move
    that did not arrive (a creaky voice is measured an octave off now and then)."""
    hz = voice_pitch(y, SR)
    target, tol = want(i)
    own = original_voice(i)
    theirs = halves(own, SR_IN) if own is not None else None
    if not hz or not target:
        return y, 1.0, round(jump(halves(y, SR), theirs), 3)
    step = 1.0 if 1 / tol <= target / hz <= tol else float(min(SHIFT, max(1 / SHIFT, target / hz)))
    lo, hi = band(i, hz * step)                                       # around the take's own level after the step
    if step == 1.0 and all(lo <= p <= hi for p in quarters(y, SR) if p):
        return y, 1.0, round(jump(halves(y, SR), theirs), 3)
    try:
        moved = repitch(y, SR, step, lo, hi)
    except Exception as e:                                            # no Praat: the take as it is, counted as off
        print(f"  pitch of {i} not moved ({type(e).__name__}: {str(e)[:100]})", flush=True)
        return y, 1.0, round(abs(float(np.log2(target / hz))) + jump(halves(y, SR), theirs), 3)
    now = voice_pitch(moved, SR) or hz * step
    off = abs(float(np.log2(target / now)))
    return moved, round(step, 3), round(jump(halves(moved, SR), theirs) + (off if off > np.log2(tol) else 0.0), 3)


jobs, kept, silent = [], [], []
for i, x in enumerate(lines[: args.limit or None]):
    if x.get("song"):                                                # also in a job translated before it was marked
        kept.append(x["id"])
        continue
    if x["id"] not in tr:
        continue
    nxt = next((y["start"] for y in lines[i + 1:] if y["start"] > x["start"] + 0.05), x["end"] + 3.0)
    window = max(x["dur"], nxt - x["start"] - 0.08)                 # until the next line starts
    if non_verbal(tr[x["id"]]) or non_verbal_src(x[src_key]):
        kept.append(x["id"])
        continue
    if (not own_voice(x) and x["id"] not in READ and x["id"] not in PHONE  # a studio's jingle: only its name, in no
            and same_name(x[src_key], tr[x["id"]])):                  # one's voice
        kept.append(x["id"])
        continue
    if stem_peak_db(x) < SILENT_DB:  # words the recognition heard in silence: the original sound stays
        kept.append(x["id"])
        silent.append(x["id"])
        continue
    need = natural_s(tr[x["id"]])
    need = need * (1.3 if need < 1.5 else 1.15) if need else x["dur"]  # the rate is a median: short shouts need more
    base = max(0.8, x["dur"])                                        # 2 words in 0.6 s came out garbled
    roomy = max(0.8, min(window + OVERRUN, max(base, need)))         # more time when the text needs it and it fits
    refs = []
    pool = REFS.get(CHAR[x["id"]], [])
    aim = want(x["id"])[0]

    def far(n):                                                      # octaves from the reference's pitch to the line's
        hz = PITCH.get(pool[n][2])
        return abs(float(np.log2(hz / aim))) if hz and aim else 0.0

    order = sorted(range(len(pool)), key=lambda n: (far(n) - emotion_sim(x, LINE_BY_ID[pool[n][2]]), n))[:3]
    # the line's own voice and emotion, if clean - also a short one (>= SHORT_REF s) when none of the speaker's
    # references has its delivery (a calm question vs a speaker who only shouts elsewhere); a clone that repeats the
    # original words fails the hearing check and the next reference is tried
    matched = order and emotion_sim(x, LINE_BY_ID[pool[order[0]][2]]) >= EMOTION_MATCH
    own_min, own_snr = (args.min_ref, 3.0) if matched else (SHORT_REF, -3.0)  # the clip is cut from the voice stem
    if CHAR[x["id"]] in MADE:
        refs, order = [("made", None)], []                           # the voice is made when the model is loaded
    elif x["dur"] >= own_min and snr_db(x) > own_snr and typical(x):
        p = OUT.parent / "linerefs" / f"{x['id']}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, clip(x), SR_REF)                                 # always: older runs cut it without silence
        refs.append(("line", (str(p), x[src_key])))                # 2026-12-08, user listening: the own clip alone
                                                                     # beat it joined after a long clean line
    refs += [(f"speaker{n}", pool[n][:2]) for n in order]
    if not refs:
        continue
    jobs.append(dict(id=x["id"], text=tr[x["id"]], refs=refs, base=base, roomy=roomy, window=round(window, 2),
                     short=roomy < 1.5))

old = {}
if (OUT / "runs.json").exists():
    old = {r["id"]: r for r in json.loads((OUT / "runs.json").read_text())["runs"]}
print(f"{len(jobs)} lines with a {args.lang} translation, translations from {TR.name}", flush=True)

from omnivoice import OmniVoice  # noqa: E402
from transformers import pipeline  # noqa: E402

t0 = time.perf_counter()
tts = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
SR = tts.sampling_rate
LANG = {"ar": "arb"}.get(args.lang, args.lang)
OVOZ = None
if args.lang in ("uz", "ky", "tg", "tk") and args.check_python:     # languages Whisper does not know (well)
    bench_bin = str(Path.home() / "stt_bench/bin")                  # Ovoz decodes audio with ffmpeg
    OVOZ = subprocess.Popen([args.check_python, str(Path(__file__).parent / "asr_check_server.py"), args.lang],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                            env={**os.environ, "PATH": bench_bin + os.pathsep + os.environ.get("PATH", "")})
    while (line := OVOZ.stdout.readline()) and not line.startswith("@@ready"):
        pass
    if not line:
        raise SystemExit("the hearing check (asr_check_server.py) did not start")
    TMP = Path(tempfile.mkdtemp())
    asr = None
else:
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16,
                   device="cuda:0")
WL = {"ru": "russian", "en": "english", "uz": "uzbek", "kk": "kazakh", "tr": "turkish", "zh": "chinese",
      "ar": "arabic", "es": "spanish", "fr": "french", "de": "german", "hi": "hindi"}
print(f"OmniVoice + {('Ovoz' if args.lang == 'uz' else 'GigaAM') if OVOZ else 'Whisper'} loaded in {time.perf_counter() - t0:.1f} s", flush=True)
HALLUCINATION = re.compile(r"(?i)субтитр|редактор субтитров|dimatorzok|amara\.org|subtitles by|thanks for watching"
                           r"|продолжение следует")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
    s = re.sub(r"[ʻʼ‘’`']", "", s)                                 # Uzbek o' / gʻ: written either way
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def cer(ref, hyp):
    a, b = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    if HALLUCINATION.search(hyp) and not HALLUCINATION.search(ref):
        return 9.0                                                    # Whisper heard noise, not speech
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(1, len(a))


FILLER = re.compile(r"^(?:э+|м+|хм+|эх|ах|ох|ух|uh+|um+|hm+|eh)$")


def edge_misses(ref, hyp):
    """0-2: the first / last word of the text not heard (fillers like "э" are skipped - Whisper drops them)."""
    from difflib import SequenceMatcher

    def words(s):                                                     # Uzbek o' / oʻ: the same letter
        s = re.sub(r"[ʻʼ‘’`']", "", s.lower().replace("ё", "е"))
        return [w for w in re.findall(r"\w+", s) if not FILLER.match(w)]

    def same(a, b):
        return a[:3] == b[:3] or (a.isdigit() != b.isdigit()) or SequenceMatcher(None, a, b).ratio() >= 0.6

    def whole(a, b):                                                  # short words must be heard whole ("сон" != "со")
        return a == b or SequenceMatcher(None, a, b).ratio() >= 0.86 if len(a) <= 4 else same(a, b)

    t, h = words(ref), words(hyp)
    if not t or not h:
        return 0
    cut = bool(re.search(r"(\.\.\.|…)\s*$", hyp.strip())) and not re.search(r"(\.\.\.|…)\s*$", ref.strip())
    return int(not whole(t[0], h[0])) + int(cut or not whole(t[-1], h[-1]))


def heard(y):
    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000) if SR != 16000 else y
    if OVOZ:
        f = TMP / "take.wav"
        sf.write(f, y16, 16000)
        OVOZ.stdin.write(f"{f}\n")
        OVOZ.stdin.flush()
        while (line := OVOZ.stdout.readline()) and not line.startswith("@@"):
            pass
        return json.loads(line[2:])["text"].strip() if line else ""
    long = {"return_timestamps": True} if len(y16) > 30 * 16000 else {}  # Whisper takes 30 s, longer = long-form
    return asr({"raw": y16, "sampling_rate": 16000}, **long,
               generate_kwargs={"language": WL.get(args.lang, args.lang), "task": "transcribe"})["text"].strip()


SRC = m.get("lang")
if asr is not None and SRC and SRC != args.lang:
    from transformers.models.whisper.tokenization_whisper import LANGUAGES  # noqa: E402
    _codes = list(LANGUAGES)
    LID_IDS = torch.tensor([asr.tokenizer.convert_tokens_to_ids(f"<|{c}|>") for c in _codes], device=asr.model.device)
    SRC_I = _codes.index(SRC) if SRC in _codes else None
    SOT = asr.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
else:
    SRC_I = None


def foreign(y):
    """log10 of Whisper's language-ID probability that the take is in the source language (None: not measured)."""
    if SRC_I is None:
        return None
    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000) if SR != 16000 else y
    f = asr.feature_extractor(y16, sampling_rate=16000, return_tensors="pt").input_features
    f = f.to(asr.model.device, asr.model.dtype)
    with torch.no_grad():
        lg = asr.model(input_features=f, decoder_input_ids=torch.tensor([[SOT]], device=asr.model.device)).logits[0, -1]
    return round(float(torch.log_softmax(lg.float()[LID_IDS], 0)[SRC_I]) / np.log(10), 2)


def synth(text, ref, dur, seed):
    torch.manual_seed(seed)
    return np.asarray(tts.generate(text=text, language=LANG, ref_audio=ref[0], ref_text=ref[1], duration=dur,
                                   fade_duration=0.01)[0], dtype=np.float32).reshape(-1)


def make_voice(c, n):
    """A voice for a character, from a description: of 6 seeds the clear one closest to MADE_HZ. It speaks his own
    longest lines, so the clone hears the target language. Kept for the next runs. n: which made voice of his gender.
    -> (wav, its text)"""
    gender, age = MADE[c]
    slug = re.sub(r"[^a-z0-9]+", "_", c)[:40].strip("_") or "spk"
    p = OUT.parent / "madevoices" / args.lang / f"{slug}.wav"
    if p.exists() and p.with_suffix(".txt").exists():
        return str(p), p.with_suffix(".txt").read_text()
    p.parent.mkdir(parents=True, exist_ok=True)
    own = sorted((j["text"] for j in jobs if CHAR[j["id"]] == c), key=len, reverse=True)
    more = sorted((j["text"] for j in jobs if 40 <= len(j["text"]) <= 90), key=len, reverse=True)
    text = ""
    for t in own + more:                                               # 4-8 s of speech
        if len(text) >= 60:
            break
        if len(text) + len(t) <= 160 or not text:
            text = f"{text} {t}".strip()
    want_hz, best = MADE_HZ[gender][n % 3], None
    how = f"male, {age}, very low pitch" if gender == "man" else f"female, {age}, moderate pitch"
    for seed in range(100 * n, 100 * n + 6):
        torch.manual_seed(seed + (1000 if gender == "woman" else 0))
        y = np.asarray(tts.generate(text=text, language=LANG, instruct=how, fade_duration=0.01)[0],
                       dtype=np.float32).reshape(-1)
        hz = voice_pitch(y, SR)
        score = cer(text, heard(y)) + (abs(float(np.log2(hz / want_hz))) if hz else 9.0)
        if best is None or score < best[0]:
            best = (score, y, hz)
    sf.write(p, np.concatenate([np.zeros(int(0.15 * SR), np.float32), best[1], np.zeros(int(0.3 * SR), np.float32)]), SR)
    p.with_suffix(".txt").write_text(text)
    print(f"  a {gender}'s voice for {c}: {age}, {best[2] or 0:.0f} Hz", flush=True)
    return str(p), text


def plan(j):
    """Takes to try, in order: (reference name, reference, duration, seed)."""
    refs = j["refs"]
    if refs[0][0] == "made":                                          # one reference: only the seed changes
        return [("made", refs[0][1], j["roomy"], seed) for seed in range(args.attempts)]
    first = refs[0]
    tries = [(first[0], first[1], j["roomy"], 0)]
    for name, ref in refs[1:]:                                        # other (clean) references
        tries.append((name, ref, j["roomy"], 0))
    tries.append((first[0], first[1], j["roomy"], 1))                 # same voice, another seed
    if j["short"]:                                                     # short lines: cheap, and the most fragile
        tries += [(name, ref, j["roomy"], 2) for name, ref in refs[:2]]
    return tries[: max(1, args.attempts + (2 if j["short"] else 0))]


def voice(j, tries, best=None):
    """Takes in order until one is clear, whole and not foreign-sounding; the best take so far wins.
    best = (cer, audio, ref name, duration, heard, score, edge misses, foreign, squeak) or None."""
    takes = []
    cry = bool(best and best[8])
    for name, ref, dur, seed in tries:
        try:
            y = synth(j["text"], ref, dur, seed)
        except Exception as e:                                        # OOM / model error: next take
            takes.append(dict(ref=name, dur=round(dur, 2), error=f"{type(e).__name__}: {e}"[:200]))
            torch.cuda.empty_cache()
            continue
        if not len(y):
            takes.append(dict(ref=name, dur=round(dur, 2), error="empty output"))
            continue
        raw = y
        y, step, sq = fit(j["id"], y)                                 # at the line's pitch, before it is heard
        moved = y is not raw                                          # also: a stretch of it brought to the rest
        if j["id"] in PHONE and (lows_db(y, SR) or 0.0) > THIN_DB - 5:  # cloned from a cut voice it can be thin
            y = on_phone(y, SR)                                       # already: cut twice it had 18 dB less than hers
        hyp = heard(y)
        c, e = cer(j["text"], hyp), edge_misses(j["text"], hyp)
        fg = foreign(y)
        accent = fg is not None and fg > ACCENT_LOG10
        cry = cry or sq > 0
        takes.append(dict(ref=name, dur=round(dur, 2), cer=round(c, 3), edge_misses=e, heard=hyp[:200], foreign=fg,
                          squeak=sq, shift=step, moved=moved))
        score = c + 0.1 * e + (0.1 + 0.05 * (fg - ACCENT_LOG10) if accent else 0)  # lost edge word 10 %, accent 10 %+
        score += (0.05 + 0.5 * sq if sq else 0) + 0.1 * abs(float(np.log2(step)))  # a pitch out of reach; a long step
        if best is None or score < best[5]:
            best = (c, y, name, dur, hyp, score, e, fg, sq)
        if c <= args.max_cer and not e and not accent and not cry:
            break
    return best, takes


def record(j, best, takes, t):
    if best is not None:
        sf.write(OUT / f"{j['id']}.wav", best[1], SR)
    runs[j["id"]] = dict(
        id=j["id"], made=CHAR[j["id"]] in MADE, read=j["id"] in READ, phone=j["id"] in PHONE,
        ref=best[2] if best else None, dur=round(best[3], 2) if best else None,
        audio_s=round(len(best[1]) / SR, 2) if best else 0, slot_s=j["base"], window_s=j["window"],
        cer=round(best[0], 3) if best else None, edge_misses=best[6] if best else None,
        foreign=best[7] if best else None, squeak=best[8] if best else None,
        heard=best[4][:200] if best else None, takes=takes,
        gen_s=round(time.perf_counter() - t, 2), error=None if best else (takes[-1]["error"] if takes else "no take"),
    )


def native_refs(j, n=2):
    """This speaker's lines voiced in this run that came out clear, whole and not foreign-sounding (1.5-8 s), as
    references: (name, (wav with 0.15 / 0.3 s of silence around, its text))."""
    ok = [r for r in runs.values() if r["id"] != j["id"] and CHAR[r["id"]] == CHAR[j["id"]] and typical(BYID[r["id"]])
          and r["id"] not in PHONE                                    # its take is cut like a phone
          and r.get("cer") is not None and r["cer"] <= 0.05 and not r.get("edge_misses")
          and not r.get("squeak") and (r.get("foreign") is None or r["foreign"] < ACCENT_LOG10 - 1.0)
          and 1.5 <= (r.get("audio_s") or 0) <= 8]
    out = []
    for r in sorted(ok, key=lambda r: (r.get("foreign") or -99, -r["audio_s"]))[:n]:
        y, _ = librosa.load(str(OUT / f"{r['id']}.wav"), sr=SR, mono=True)
        q = OUT.parent / "nativerefs" / args.lang / f"{r['id']}.wav"
        q.parent.mkdir(parents=True, exist_ok=True)
        sf.write(q, np.concatenate([np.zeros(int(0.15 * SR), np.float32), y, np.zeros(int(0.3 * SR), np.float32)]), SR)
        out.append((f"native:{r['id']}", (str(q), tr[r["id"]])))
    return out


BYID = {x["id"]: x for x in lines}
BEST = {}
runs = {}
t1 = time.perf_counter()
for c in MADE:
    mine = [j for j in jobs if CHAR[j["id"]] == c]
    if mine:
        n = [k for k in MADE if MADE[k][0] == MADE[c][0]].index(c)
        ref = make_voice(c, n)
        USUAL[c] = voice_pitch(librosa.load(ref[0], sr=SR, mono=True)[0], SR) or MADE_HZ[MADE[c][0]][n % 3]
        for j in mine:
            j["refs"] = [("made", ref)]
redone = 0
for k, j in enumerate(jobs):
    p = OUT / f"{j['id']}.wav"
    prev = old.get(j["id"])
    same_check = prev and ("foreign" in prev or SRC_I is None)     # voiced with the accent check (or none applies)
    if prev and (bool(prev.get("made")) != (CHAR[j["id"]] in MADE)  # voiced in the reader's voice before (or the
                 or bool(prev.get("read")) != (j["id"] in READ)      # other way round), or before the voices on
                 or bool(prev.get("phone")) != (j["id"] in PHONE)):  # the phone were told apart
        prev = None
        same_check = False
    marked = prev and "\u0301" in prev.get("say", "")             # voiced with stress marks (only on 2026-12-22): again
    if p.exists() and same_check and not marked and prev.get("error") is None and prev.get("edge_misses") is not None:
        if prev.get("squeak") is None and prev.get("cer") is not None:  # voiced before the pitch was checked
            prev["squeak"] = fit(j["id"], librosa.load(str(p), sr=SR, mono=True)[0])[2]
        if (prev.get("cer") is not None and prev["cer"] <= args.max_cer and not prev["edge_misses"]
                and not prev["squeak"]):
            runs[j["id"]] = prev                                      # voiced and checked before
            continue
        if prev.get("cer") is None:                                   # voiced by an older version: check it first
            y_old, _ = librosa.load(str(p), sr=SR, mono=True)
            c_old = cer(j["text"], heard(y_old))
            if c_old <= args.max_cer:
                runs[j["id"]] = {**prev, "cer": round(c_old, 3), "checked": "existing"}
                continue
    redone += 1
    t = time.perf_counter()
    best, takes = voice(j, plan(j))
    BEST[j["id"]] = best
    record(j, best, takes, t)
    if k % 25 == 0 or not best or best[0] > args.max_cer:
        r = runs[j["id"]]
        print(f"  {k + 1}/{len(jobs)} {j['id']} ref={r['ref']} cer={r['cer']} takes={len(takes)} "
              f"dur={r['dur']}/{j['base']}s", flush=True)

# Second pass: lines still unclear or foreign-sounding (mostly short shouts cloned from a reference in the original
# language) try this speaker's lines voiced above as the reference - the voice in the target language, no accent.
again = [j for j in jobs if j["id"] in BEST and (BEST[j["id"]] is None or
                                                BEST[j["id"]][0] > args.max_cer or BEST[j["id"]][6]
                                                or (BEST[j["id"]][7] or -99) > ACCENT_LOG10 or BEST[j["id"]][8])]
for j in again:
    refs = native_refs(j)
    if not refs and BEST[j["id"]] is not None:
        continue
    t = time.perf_counter()
    tries = [(name, ref, j["roomy"], 0) for name, ref in refs]
    tries += [(refs[0][0], refs[0][1], j["roomy"], 1)] if refs else []
    if BEST[j["id"]] is None:                                         # nothing came out (2026-12-08: "Ох, ох, вот это
        plain = re.sub(r"(\.\.\.|…)+", ".", j["text"]).strip()       # да..." empty in every take): plain text too
        tries += [(name, ref, j["roomy"], 2) for name, ref in (refs[:1] + j["refs"][:2])]
        j = {**j, "text": plain}
    best, takes = voice(j, tries, BEST[j["id"]])
    if best is None:
        continue
    record(j, best, runs[j["id"]]["takes"] + takes, t - runs[j["id"]]["gen_s"])
    r = runs[j["id"]]
    print(f"  again {j['id']} ref={r['ref']} cer={r['cer']} foreign={r['foreign']}", flush=True)

# Third pass: one voice per character. Every voiced line's fingerprint is compared with its character's mean dubbed
# voice; a line below VOICE_OUTLIER (2026-12-09: OmniVoice now and then gives a take another timbre even from the
# right reference) is voiced again from the character's most typical dubbed lines, and the new take replaces it only
# when it is clear and closer to the character.
VOICE_OUTLIER = 0.5
outliers_fixed, outliers_left = [], []
if args.voiceprint_python:
    VPS = subprocess.Popen([args.voiceprint_python, str(Path(__file__).parent / "voiceprint_server.py")],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    while (line := VPS.stdout.readline()) and not line.startswith("@@ready"):
        pass

    def voiceprint(path):
        VPS.stdin.write(f"{path}\n")
        VPS.stdin.flush()
        while (ln := VPS.stdout.readline()) and not ln.startswith("@@"):
            pass
        v = json.loads(ln[2:]) if ln else None
        return np.array(v) if v else None

    JOB = {j["id"]: j for j in jobs}
    prints = {i: voiceprint(OUT / f"{i}.wav") for i, r in runs.items()  # not the takes cut like a phone
              if i in JOB and i not in PHONE and r.get("error") is None and (r.get("audio_s") or 0) >= 0.6}
    prints = {i: v for i, v in prints.items() if v is not None}
    for c in sorted({CHAR[i] for i in prints}):
        ids = [i for i in prints if CHAR[i] == c]
        if len(ids) < 3:
            continue
        cen = np.mean([prints[i] for i in ids], 0)
        cen /= np.linalg.norm(cen)
        sims = {i: float(prints[i] @ cen) for i in ids}
        for i in ids:
            runs[i]["voice_sim"] = round(sims[i], 3)
        odd = [i for i in ids if sims[i] < VOICE_OUTLIER]
        anchors = [i for i in sorted(ids, key=lambda i: -sims[i])
                   if i not in odd and (runs[i].get("cer") if runs[i].get("cer") is not None else 1) <= 0.05][:2]
        if not odd or not anchors:
            continue
        refs = []
        for a in anchors:                                              # typical dubbed lines, padded like the others
            y, _ = librosa.load(str(OUT / f"{a}.wav"), sr=SR, mono=True)
            q = OUT.parent / "anchorrefs" / args.lang / f"{a}.wav"
            q.parent.mkdir(parents=True, exist_ok=True)
            sf.write(q, np.concatenate([np.zeros(int(0.15 * SR), np.float32), y, np.zeros(int(0.3 * SR), np.float32)]), SR)
            refs.append((f"anchor:{a}", (str(q), tr[a])))
        for i in odd:
            j, t = JOB[i], time.perf_counter()
            best, takes = voice(j, [(n, r, j["roomy"], 0) for n, r in refs] + [(refs[0][0], refs[0][1], j["roomy"], 1)])
            ok = (best is not None and best[0] <= args.max_cer and not best[6]
                  and best[8] <= (runs[i].get("squeak") or 0)
                  and not (best[7] is not None and best[7] > ACCENT_LOG10))
            new_sim = None
            if ok:
                tmp = OUT.parent / "anchorrefs" / f"_{args.lang}_{i}.wav"
                sf.write(tmp, best[1], SR)
                v = voiceprint(tmp)
                new_sim = float(v @ cen) if v is not None else None
                ok = new_sim is not None and new_sim > sims[i] + 0.05
            if ok:
                record(j, best, runs[i]["takes"] + takes, t - runs[i]["gen_s"])
                runs[i]["voice_sim"] = round(new_sim, 3)
                outliers_fixed.append(i)
            else:
                runs[i]["takes"] = runs[i]["takes"] + takes
                outliers_left.append(i)
            print(f"  voice {i} ({c[:20]}): {sims[i]:.2f} -> {runs[i]['voice_sim']:.2f}", flush=True)
    VPS.stdin.close()

cers = [r["cer"] for r in runs.values() if r.get("cer") is not None]
info = dict(
    lang=args.lang, translations=TR.name, sample_rate=SR, lines=len(jobs),
    voiced=sum(1 for r in runs.values() if r.get("error") is None), failed=[r["id"] for r in runs.values() if r.get("error")],
    redone=redone, max_cer=args.max_cer, cer_median=round(float(np.median(cers)), 3) if cers else None,
    unclear=[r["id"] for r in runs.values() if r.get("cer") is not None and (r["cer"] > args.max_cer
                                                                             or r.get("edge_misses"))],
    foreign_sounding=[r["id"] for r in runs.values() if (r.get("foreign") or -99) > ACCENT_LOG10],
    too_high=[r["id"] for r in runs.values() if r.get("squeak")],
    made_voices={c: age for c, (_, age) in MADE.items()}, read_by_voice_over=len(READ & set(runs)),
    on_the_phone=len(PHONE & set(runs)),
    pitch_moved=sum(1 for r in runs.values() if any(t.get("moved") for t in r.get("takes") or [])),
    voice_outliers_fixed=outliers_fixed, voice_outliers_left=outliers_left,
    kept_original=kept,
    silent=silent,
    gen_s=round(time.perf_counter() - t1, 1), speaker_refs={k: [r[2] for r in v] for k, v in REFS.items()},
    runs=sorted(runs.values(), key=lambda r: r["id"]),
)
(OUT / "runs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print({k: v for k, v in info.items() if k not in ("runs", "speaker_refs")})
