"""Voice every translated line of an episode with OmniVoice, and check every line by ear (Whisper).

Voice sample (the clip whose voice is cloned): one per character, for all his lines - his cleanest long line at his
speaking pitch, in his usual colour and voice; a second and a third one for the lines he says well above or below that
pitch. Until 2026-12-26 a line of 2 s and more was cloned from itself and the others from the three of six clips
closest to it: the user heard the voice of one character go thin and full again from line to line (dub_tone.py).
The price: a take's delivery now comes from the character's sample, not from the line's own sound - which is why a
raised voice and a low one have samples of their own, and why the editor lets a person clone a line from itself.
Before a character is voiced his main sample is tuned (tune): of his three best clips the one whose clones speak at
his speaking pitch, moved a little if they still do not. What was chosen is kept in voices.json for later runs.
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
first, as if not her voice, then clear"; 2026-12-26: "it becomes too thin"): the clone does not keep the pitch of its
sample exactly (0.85-1.13 of it), a cry came out at 500-590 Hz, and many takes begin high and go on at the right
pitch. Each line has a pitch to be at (dub_pitch.aimed: half of the actor's rise or fall against the character's
speaking pitch, kept within 0.75-1.35 of that pitch); a take further than 15 % from it is brought back inside
(PSOLA, the timbre kept, the smallest move, 1.3x at most), a stretch of it outside the line's band is brought back,
and a take out of reach is voiced again - the closest clear take wins.
Voices that are not the character's (2026-12-24): a line the voice-over reader says ("read", the cast step) is voiced
from the character's other lines or in a voice made from a description; a line on the phone (the original has no
lows there) from the character's full lines, and the take is cut to the phone's band.
Songs (the cast step marks sung phrases): not voiced, the mix keeps the original.
Non-verbal lines (only "о-о-о", "э-э", "ах", ... in the translation): not voiced - the mix keeps the original sound
there (TTS reads them as letters and Whisper hallucinates on them).
A word written long ("Нееееет!!", "Не-е-ет!") goes to the model as the word ("Нет!!", dub_text.unstretched) and is
compared with what was heard the same way: read letter by letter it came out as "Не едет." in every take, and the
letter count then preferred that to the one take that said "Нет." (2026-12-29, a line added in the editor).
The length such a word was written with is given to the take afterwards: its vowel is held (drawn, dub_pitch.held) -
the model does not hold one, whatever time it is given - so that a line of one such word lasts as long as the line.
2026-12-04, comedy episode: short lines from one noisy speaker reference had CER 0.55 (44 of 65 unclear).
Resumable: lines already voiced and checked are kept; lines voiced by an older version (no check) are checked first
and redone only if unclear.
The studio's editor (dub_edits.py): --edits lays a person's changes over the lines - other words, another character,
a clip chosen by hand to clone from, a pitch moved by hand, a line left as the original or silent; --only voices just
the named lines, again, and keeps every take of a line as one of its versions (tts/<lang>/versions/<id>.<n>.wav).
Usage: dub_episode_tts.py <set dir> <lang> [--translations translate_<tag>_log.json] [--limit N]
       [--edits edits_<lang>.json] [--only L012,L040]   (env: envs/omnivoice)
-> <set>/tts/<lang>/<Lxxx>.wav (24 kHz) + <set>/tts/<lang>/runs.json (per line: sample, duration, CER, attempts)"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import zlib
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
import dub_edits  # noqa: E402
import dub_warm  # noqa: E402
from dub_pitch import (FOLLOW, OFF, THIN_DB, aimed, halves, held, jump, lows_db, on_phone, quarters,  # noqa: E402
                       repitch, step_to, thin_lines, voice_pitch, vowel, wanted)
from dub_text import RATE, long_vowels, same_name, units, unstretched  # noqa: E402
from dub_tone import apart, colour, recolour  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("--translations", default="", help="translate_<tag>_log.json (default: the newest one in the set)")
ap.add_argument("--max-cer", type=float, default=0.15, help="a take less clear than this is generated again")
ap.add_argument("--attempts", type=int, default=4, help="takes per line at most (+2 for lines under 1.5 s)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--edits", default="", help="edits_<lang>.json of the studio's editor (dub_edits.py)")
ap.add_argument("--only", default="", help="line ids, comma-separated: only these are voiced, again")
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
EDITS = dub_edits.load(args.edits)
ONLY = {i for i in args.only.split(",") if i}
lines, tr = dub_edits.apply(sorted(m["lines"], key=lambda x: x["start"]), tr, EDITS)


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


# Voices are told apart per CHARACTER, not per diarization label: the cast step (roles.json) names who each label is,
# and labels of the same character share their samples, so the character keeps one voice (2026-12-08: the dragon was
# split over four labels and dubbed in different voices). With voiceprints.json (dub_voiceprints.py) a line whose own
# voice is far from its character's (a distorted roar, a line the diarization gave the wrong label) is never a sample.
VOICE_TYPICAL = 0.5      # CAM++ cosine to the character's mean voice: below this a line is not its voice reference
ROLES = dub_edits.roles(json.loads((D / "roles.json").read_text()) if (D / "roles.json").exists() else {}, EDITS)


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


# The pitch of every line is measured once and kept: the editor voices one line at a time and should not wait for
# the whole episode to be measured again.
_pitch_file = OUT.parent / "pitch.json"
_known = json.loads(_pitch_file.read_text()) if _pitch_file.exists() else {}
PITCH = {}
for x in lines:
    if x["id"] in tr:
        was = _known.get(x["id"])
        PITCH[x["id"]] = (None if x.get("added") else                 # nobody says an added line in the original
                          was[2] if was and was[:2] == [x["start"], x["end"]] else line_pitch(x))
_pitch_file.write_text(json.dumps({x["id"]: [x["start"], x["end"], PITCH[x["id"]]] for x in lines if x["id"] in PITCH}))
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


# Voices made from a description, one for all the character's lines: a clone would be the woman who reads him again
# (2026-12-23: a bearded man at 233 Hz, in the hand-made dub 133).
MADE_HZ = {"man": (125, 110, 140), "woman": (215, 235, 195)}  # the first, second, third such voice

OVERRUN = 0.3            # s a line may run into the next one (dub_mix.py --overrun)
ACCENT_LOG10 = -2.0      # Whisper LID log10 p(source language) above this: the take sounds foreign


LINE_BY_ID = {x["id"]: x for x in lines}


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


PICKED_HZ = {}           # line id -> the pitch of the clip a person chose for it (None: not measured)


def want(i, follow=FOLLOW):
    """(the pitch the line's take should have, how far from it is fine); (None, _): nothing to go by.
    follow=1: where the actor is (which sample the line takes); FOLLOW: what is asked of the take."""
    if i in PICKED_HZ:                                               # the chosen clip's voice, as it is
        return PICKED_HZ[i], OFF
    c = CHAR[i]
    usual, hz = USUAL.get(c), PITCH.get(i)
    if i in READ or c in MADE:                                       # the original voice is not his: only its rise
        level = READER_HZ if i in READ and READER_HZ else ORIGINAL.get(c)   # and fall against her usual pitch count
        rise = min(1.25, max(0.85, hz / level)) if hz and level else 1.0
        return (usual * rise ** follow if usual else None), OFF
    if hz and usual and (i in PHONE or own_voice(LINE_BY_ID[i])):    # a cut voice has another fingerprint
        return (wanted if follow == 1 else aimed)(hz, usual, GENDER.get(c)), OFF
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
    A take within the tolerance stays as it is; another is moved back inside it (dub_pitch.step_to), and a stretch
    of it far from the rest (the model often begins a line high and goes on at the right pitch) is brought to the
    line's band. What is
    left also counts a take whose two halves are still at different pitches where the original's are not, and a move
    that did not arrive (a creaky voice is measured an octave off now and then)."""
    hz = voice_pitch(y, SR)
    target, tol = want(i)
    own = original_voice(i)
    theirs = halves(own, SR_IN) if own is not None else None
    if not hz or not target:
        return y, 1.0, round(jump(halves(y, SR), theirs), 3)
    step = step_to(hz, target, tol)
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


# Voice samples. A clone takes the colour of the clip it is cloned from (the room, the microphone, what the separation
# left of the music) and its pitch, so every clip a character is cloned from is another voice of his. One sample for
# all his lines; two more for the lines well above and well below his speaking pitch - a cry cloned from calm speech
# and raised by a third is thin as well - and a line goes to them only when it is that far, and stays while the
# character's next lines are. Every sample is brought to the character's colour (the median of his clean lines), and
# so is every take, a short one less: its few sounds decide its spectrum more than the voice does.
SAMPLE_S = (2.5, 10.0)   # s: a shorter clip carries too little of the voice
REGISTER = {"mid": 1.0, "high": 1.35, "low": 0.75}  # where each sample sits, of the character's speaking pitch
ENTER, LEAVE = 1.3, 1.15  # a line this far from that pitch takes the high (1/x: the low) sample; then down to LEAVE
CENTRE_OFF = 1.04        # a main sample further than this from the speaking pitch is brought to it (PSOLA) ...
CENTRE_MOST = 1.2        # ... by this much at most: the clones follow their sample's pitch (0.98 of it, 0.85-1.13)
# ... each sample in its own way: of three samples of one woman at 226-238 Hz one gave clones at 194 Hz, one at 205 and
# one at 228 (her speaking pitch is 225), and the same sample moved by PSOLA moved its clones with it. So before a
# character with TUNE_LINES lines and more is voiced, his main samples are tried on TUNE_TEXTS of his lines: the one
# whose clones come out nearest to his speaking pitch is his sample, moved once more if they are still TUNE_OK off.
# Without it 42 of that woman's 107 lines had to be raised by 12 % and more after they were voiced.
TUNE_LINES, TUNE_TEXTS, TUNE_OK, TUNE_MOST = 8, 3, 1.06, 1.15
# A character's voice, once chosen, stays: his samples, how each was moved, his speaking pitch and his colour are kept
# in voices.json and taken from there by every later run of this language - a resume, and the editor, where a line
# given to another character would otherwise change what both characters' samples are chosen from.
VOICES = OUT / "voices.json"
TUNED = json.loads(VOICES.read_text()) if VOICES.exists() else {}
MOVE = {i: k for v in TUNED.values() for i, k in (v.get("move") or {}).items()}  # sample line -> its pitch, times
for c, v in TUNED.items():
    if v.get("usual") and c not in MADE:
        USUAL[c] = v["usual"]
STICK_S = 30.0           # ... its character's next lines, this close, stay with that sample
REGISTER_S = 2.0         # s: a high / low sample may be this short, when it is ...
REGISTER_DB = 3.0        # ... this clean (voice over background, dB); else the line is cloned from the main sample
SPARES = 2               # more main samples, tried when a line stays unclear from the first
TAKE_SHARE, TAKE_DB = 0.7, 5.0  # a take goes this much of the way to its character's colour, by this much an octave


def tone_of(x):
    return colour(voc[int(x["start"] * SR_IN):int(x["end"] * SR_IN)], SR_IN)


def can_sample(c):
    """The lines a character may be cloned from: not sung, not read for him, not through a phone (if he has others)."""
    mine = [x for x in lines if CHAR[x["id"]] == c and not x.get("song") and not x.get("added")]
    mine = [x for x in mine if x["id"] not in READ] or mine
    return [x for x in mine if not thin(x)] or mine


COLOUR, TONE = {}, {}
for c in set(CHAR.values()):
    full = [x for x in can_sample(c) if SAMPLE_S[0] <= x["dur"] <= SAMPLE_S[1]]
    for x in full:
        COLOUR[x["id"]] = tone_of(x)
    known = [COLOUR[x["id"]] for x in full if typical(x) and COLOUR[x["id"]] is not None] \
        or [COLOUR[x["id"]] for x in full if COLOUR[x["id"]] is not None]
    if known:
        TONE[c] = np.median(known, 0)
for c, v in TUNED.items():
    if v.get("tone"):
        TONE[c] = np.array(v["tone"])


def worth(x, c, at):
    """How good a line is as its character's sample at the pitch `at`, in dB of voice over background: clean and
    long (as the pool of 2026-12-04 was ranked), at that pitch (a tenth of an octave off costs 8 dB), in his colour
    (1 dB a dB) and his usual voice."""
    hz = PITCH.get(x["id"])
    off = abs(float(np.log2(hz / at))) if hz and at else 0.5
    if x["id"] not in COLOUR:
        COLOUR[x["id"]] = tone_of(x)
    far = apart(COLOUR[x["id"]], TONE.get(c))
    cos = float(VP[x["id"]] @ CENTRE[c]) if x["id"] in VP and c in CENTRE else VOICE_TYPICAL
    return (snr_db(x) + 2.0 * min(x["dur"], 8.0) - 80.0 * off - (far if far is not None else 3.0)
            + 10.0 * (cos - VOICE_TYPICAL))


SAMPLES = {}             # character -> {"mid": [line, spare, ...], "high": [line], "low": [line]}
for c in sorted(set(CHAR.values())):
    mine = can_sample(c)
    if not mine or c in MADE:
        continue
    usual = USUAL.get(c) or ORIGINAL.get(c)
    xs = [x for x in mine if SAMPLE_S[0] <= x["dur"] <= SAMPLE_S[1] and typical(x)] \
        or [x for x in mine if SAMPLE_S[0] <= x["dur"] <= SAMPLE_S[1]]
    if not xs:
        xs = sorted(mine, key=lambda x: (not typical(x), -x["dur"]))[:1]
    SAMPLES[c] = {"mid": sorted(xs, key=lambda x: -worth(x, c, usual))[:1 + SPARES]}
    first = (TUNED.get(c) or {}).get("first")                         # the tuning of an earlier run chose this one
    SAMPLES[c]["mid"].sort(key=lambda x: x["id"] != first)
    taken = {x["id"] for x in SAMPLES[c]["mid"]}
    for r, (lo, hi) in (("high", (1.2, 1.6)), ("low", (0.6, 0.85))):
        there = [x for x in mine if x["id"] not in taken and REGISTER_S <= x["dur"] <= SAMPLE_S[1] and typical(x)
                 and x["id"] in VP and usual and PITCH.get(x["id"]) and lo <= PITCH[x["id"]] / usual <= hi
                 and snr_db(x) >= REGISTER_DB]
        if there:
            SAMPLES[c][r] = [max(there, key=lambda x: worth(x, c, usual * REGISTER[r]))]
    was = TUNED.get(c) or {}
    if was.get("mid") and all(i in LINE_BY_ID for i in was["mid"]):   # chosen by an earlier run: the same voice
        SAMPLES[c] = {"mid": [LINE_BY_ID[i] for i in was["mid"]],
                      **{r: [LINE_BY_ID[was[r]]] for r in ("high", "low") if was.get(r) in LINE_BY_ID}}


SAMPLE_FILES = {}


def centred(x, c):
    """How many times to move a main sample of character c so that it is at his speaking pitch (1.0: it is)."""
    hz, usual = PITCH.get(x["id"]), USUAL.get(c) or ORIGINAL.get(c)
    if not hz or not usual or 1 / CENTRE_OFF <= usual / hz <= CENTRE_OFF:
        return 1.0
    return float(min(CENTRE_MOST, max(1 / CENTRE_MOST, usual / hz)))


def sample_file(x, c, centre=False):
    """Character c's sample cut from line x, in his colour and - a main sample (centre) - at his speaking pitch
    -> (wav, its words). Named by the line: a name made of the character's would be the same file for every name in
    Cyrillic or Arabic letters. Under the language's own folder: two languages are voiced side by side, and each
    tunes its samples its own way."""
    if x["id"] not in SAMPLE_FILES:
        y = recolour(clip(x), SR_REF, TONE.get(c))
        k = MOVE.get(x["id"]) or (centred(x, c) if centre else 1.0)
        MOVE[x["id"]] = k                                             # kept: the next run cuts the same sample
        if k != 1.0:
            try:
                y = repitch(y, SR_REF, k)
            except Exception as e:                                    # no Praat: the sample as it is
                print(f"  sample {x['id']} left at its pitch ({type(e).__name__}: {str(e)[:100]})", flush=True)
        p = OUT / "refs" / f"{x['id']}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, y, SR_REF)
        SAMPLE_FILES[x["id"]] = (str(p), x[src_key])
    return SAMPLE_FILES[x["id"]]


def registers():
    """{line id: which of its character's samples it is cloned from}: the main one, or the high / low one when the
    line is to be at least ENTER away from the speaking pitch - and, once a character is there, while his next lines
    (STICK_S apart at most) are still LEAVE away: two lines at 1.15 and 1.22 of it are one voice, not two."""
    out = {}
    for c, got in SAMPLES.items():
        usual, last, at = USUAL.get(c) or ORIGINAL.get(c), "mid", -1e9
        for x in lines:
            if CHAR[x["id"]] != c or x["id"] not in tr or x.get("song"):
                continue
            aim, r = want(x["id"], 1)[0], "mid"                      # where the actor is, not half of the way
            if aim and usual:
                held = last if x["start"] - at <= STICK_S else "mid"
                k = aim / usual
                r = ("high" if k >= (LEAVE if held == "high" else ENTER) else
                     "low" if k <= 1 / (LEAVE if held == "low" else ENTER) else "mid")
            out[x["id"]] = last = r if r in got else "mid"
            at = x["end"]
    return out


REGISTER_OF = registers()
for c, got in SAMPLES.items():
    print(f"  voice of {c[:30]}: " + ", ".join(f"{r} {got[r][0]['id']} ({PITCH.get(got[r][0]['id']) or 0:.0f} Hz)"
                                              for r in ("mid", "high", "low") if r in got)
          + f"; lines {sum(1 for i, r in REGISTER_OF.items() if CHAR[i] == c)}"
          + "".join(f", {r} {n}" for r in ("high", "low")
                    if (n := sum(1 for i, k in REGISTER_OF.items() if CHAR[i] == c and k == r))), flush=True)


def samples_for(i):
    """The line's samples, the one it is cloned from first: [(name, (wav, words))], name = "<register>:<line id>"."""
    got = SAMPLES.get(CHAR[i])
    if not got:
        return []
    r = REGISTER_OF.get(i, "mid")
    order = [(r, got[r][0])] + [("mid" if n == 0 else "spare", x) for n, x in enumerate(got["mid"]) if r != "mid" or n]
    return [(f"{name}:{x['id']}", sample_file(x, CHAR[i], centre=name in ("mid", "spare"))) for name, x in order]


def toned(i, y):
    """A take in its character's colour (TAKE_SHARE of the way when it is 3 s and longer); a take from a clip chosen
    by hand keeps that clip's."""
    if i in PICKED_HZ:
        return y
    return recolour(y, SR, TONE.get(CHAR[i]), share=min(TAKE_SHARE, len(y) / SR / 3.0), most=TAKE_DB)


_words = None


def said(a, b):
    """The words the recognition heard between a and b s (a clip chosen by hand needs its words)."""
    global _words
    if _words is None:
        f = Path(m["source"].get("transcript", ""))
        f = f if f.is_absolute() else Path.home() / "stt_bench" / f
        _words = json.loads(f.read_text()) if f.is_file() else []
    return " ".join(w["word"] for w in _words if a - 0.05 <= (w["start"] + w["end"]) / 2 <= b + 0.05).strip()


_picked = {}             # clip name -> ((wav, words), its pitch): a clip chosen for a whole character is cut once


def picked_sample(i, spec):
    """The clip a person chose for line i -> (name, (wav, words)): a whole line ("line:<id>") or any stretch of the
    original ("clip:<start>-<end>"), cut as the samples are and left in its own colour."""
    if spec.get("line") in LINE_BY_ID:
        x = LINE_BY_ID[spec["line"]]
        name, words = f"line:{x['id']}", x[src_key]
    else:
        a, b = float(spec["start"]), float(spec["end"])
        x = {"start": a, "end": b}
        name, words = f"clip:{a:.2f}-{b:.2f}", (spec.get("text") or "").strip() or said(a, b)
    if name not in _picked:
        y = clip(x)
        p = OUT / "refs" / "picked" / f"{name.replace(':', '_')}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, y, SR_REF)
        _picked[name] = ((str(p), words or "."), voice_pitch(y, SR_REF))
    PICKED_HZ[i] = _picked[name][1]
    return name, _picked[name][0]


jobs, kept, silent = [], [], []
for i, x in enumerate(lines[: args.limit or None]):
    forced = x.get("force")                                          # the editor: voiced whatever the rules below say
    if x.get("song") and not (forced and x["id"] in tr):             # also in a job translated before it was marked
        kept.append(x["id"])
        continue
    if x["id"] not in tr:
        continue
    if x["mode"]:                                                    # the editor: the original sound, or silence
        if x["mode"] == "original":
            kept.append(x["id"])
        continue
    slot = x["until"] - x["at"] if (x["at"], x["until"]) != (x["start"], x["end"]) else x["dur"]  # where the dub
                                                                     # sits: the line's own place, or
    nxt = min((y["at"] for y in lines if y["at"] > x["at"] + 0.05 and y["mode"] != "mute"),  # moved by hand
              default=x["until"] + 3.0)
    window = max(slot, nxt - x["at"] - 0.08)                         # until the next line starts
    if not forced and (non_verbal(tr[x["id"]]) or non_verbal_src(x[src_key])):
        kept.append(x["id"])
        continue
    if (not forced and not own_voice(x) and x["id"] not in READ and x["id"] not in PHONE  # a studio's jingle: only
            and same_name(x[src_key], tr[x["id"]])):                  # its name, in no one's voice
        kept.append(x["id"])
        continue
    if not forced and not x.get("added") and stem_peak_db(x) < SILENT_DB:  # words heard in silence: the sound stays
        kept.append(x["id"])
        silent.append(x["id"])
        continue
    need = natural_s(tr[x["id"]])
    need = need * (1.3 if need < 1.5 else 1.15) if need else slot    # the rate is a median: short shouts need more
    base = max(0.8, slot)                                            # 2 words in 0.6 s came out garbled
    roomy = max(0.8, min(window + OVERRUN, max(base, need)))         # more time when the text needs it and it fits
    long = long_vowels(tr[x["id"]], args.lang)                       # "Нееееет!!": the vowel is held after the take
    if long and len({n for n, *_ in long}) == long[0][1]:            # only such words: the time the words take, and
        roomy = max(0.8, min(window + OVERRUN, need))                # the rest of the line is the held vowels'
    spec = dub_edits.picked(x, EDITS)
    if ONLY and x["id"] not in ONLY:
        # The editor voices a line or two and the rest stay as they are: their samples are not cut again. 2026-12-28,
        # one line of a 565-line episode: 8.5 s of the script's 17 went on cutting, colouring and measuring the
        # samples of the other 564 (a clip chosen for a character 157 times over), 2 s on voicing the line.
        refs = None if spec or CHAR[x["id"]] in MADE or SAMPLES.get(CHAR[x["id"]]) else []
    elif spec:
        refs = [picked_sample(x["id"], spec)]
    else:
        refs = [("made", None)] if CHAR[x["id"]] in MADE else samples_for(x["id"])  # made: when the model is loaded
    if refs is not None and not refs:
        continue
    jobs.append(dict(id=x["id"], text=tr[x["id"]], refs=refs, base=base, roomy=roomy, window=round(window, 2),
                     short=roomy < 1.5, turn=0, pitch=dub_edits.tuning(x, EDITS)[1], long=long, slot=round(slot, 2),
                     recipe=dub_edits.recipe(x, tr[x["id"]], spec, dub_edits.tuning(x, EDITS)[1])))

old, _before = {}, {}
if (OUT / "runs.json").exists():
    _before = json.loads((OUT / "runs.json").read_text())
    old = {**(_before.get("shelved") or {}), **{r["id"]: r for r in _before["runs"]}}
print(f"{len(jobs)} lines with a {args.lang} translation, translations from {TR.name}", flush=True)

from omnivoice import OmniVoice  # noqa: E402
from transformers import pipeline  # noqa: E402

t0 = time.perf_counter()
_fresh = not dub_warm.has("omnivoice")                               # dub_warm: models stay between the editor's asks
tts = dub_warm.keep("omnivoice", lambda: OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0",
                                                                    dtype=torch.float16))
SR = tts.sampling_rate
LANG = {"ar": "arb"}.get(args.lang, args.lang)
OVOZ = None
if args.lang in ("uz", "ky", "tg", "tk") and args.check_python:     # languages Whisper does not know (well)
    def _check():
        bench_bin = str(Path.home() / "stt_bench/bin")              # Ovoz decodes audio with ffmpeg
        p = subprocess.Popen([args.check_python, str(Path(__file__).parent / "asr_check_server.py"), args.lang],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                             env={**os.environ, "PATH": bench_bin + os.pathsep + os.environ.get("PATH", "")})
        while (line := p.stdout.readline()) and not line.startswith("@@ready"):
            pass
        if not line:
            raise SystemExit("the hearing check (asr_check_server.py) did not start")
        return p

    OVOZ = dub_warm.keep(f"check {args.lang} {args.check_python}", _check, alive=lambda p: p.poll() is None)
    TMP = dub_warm.keep("check folder", lambda: Path(tempfile.mkdtemp()), alive=lambda d: d.is_dir())
    asr = None
else:
    asr = dub_warm.keep("whisper", lambda: pipeline("automatic-speech-recognition",
                                                    model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16,
                                                    device="cuda:0"))
WL = {"ru": "russian", "en": "english", "uz": "uzbek", "kk": "kazakh", "tr": "turkish", "zh": "chinese",
      "ar": "arabic", "es": "spanish", "fr": "french", "de": "german", "hi": "hindi"}
print(f"OmniVoice + {('Ovoz' if args.lang == 'uz' else 'GigaAM') if OVOZ else 'Whisper'} "
      f"{'loaded' if _fresh else 'kept in memory, ready'} in {time.perf_counter() - t0:.1f} s", flush=True)
HALLUCINATION = re.compile(r"(?i)субтитр|редактор субтитров|dimatorzok|amara\.org|subtitles by|thanks for watching"
                           r"|продолжение следует")


def norm(s):
    s = unstretched(unicodedata.normalize("NFKC", s), args.lang).lower().replace("ё", "е")  # "Нееет" is "Нет"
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
        s = re.sub(r"[ʻʼ‘’`']", "", unstretched(s, args.lang).lower().replace("ё", "е"))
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


def heard_words(y):
    """What is heard in a take, and where each of its words is: (text, [(start, end)] or None when the check cannot
    tell - Ovoz and GigaAM give no times)."""
    if asr is None or len(y) > 30 * SR:
        return heard(y), None
    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000) if SR != 16000 else y
    try:
        out = asr({"raw": y16, "sampling_rate": 16000}, return_timestamps="word",
                  generate_kwargs={"language": WL.get(args.lang, args.lang), "task": "transcribe"})
    except Exception as e:                                            # no word times from this model: the text alone
        print(f"  no word times ({type(e).__name__}: {str(e)[:100]})", flush=True)
        return heard(y), None
    spans = [c["timestamp"] for c in out.get("chunks") or [] if re.search(r"\w", c["text"])]
    ok = spans and all(a is not None and b is not None for a, b in spans)
    return out["text"].strip(), ([(float(a), float(b)) for a, b in spans] if ok else None)


HOLD_LETTER = 0.12       # s a vowel is held for every letter over the word's own, in a line that has other words too


def drawn(j, y, words):
    """A take of a line with a word written long, that word's vowel held -> (audio, seconds added, seconds it is
    still short of what was asked: the vowels of the model's takes are 0.09-0.16 s long and none is made more than
    dub_pitch.HOLD_MOST times longer, so a take with a longer vowel is worth another try). Only a word of
    one vowel ("Нееет", "Стооой", "Дааа"): in a longer word ("Мамааа") the vowel is not found, and the word stays
    as the model said it. A line of such words alone lasts as long as the line (the take's own sound is counted the
    way the mix cuts it); in a line with other words the vowel gets HOLD_LETTER for each letter it was written
    over; never more than the time until the next line. words: where the take's words are (heard_words), needed
    when the line has more than one."""
    marks = [k for k in j["long"] if k[2] == "only" and (k[1] == 1 or (words and len(words) == k[1]))]
    if not marks:
        return y, 0.0, 0.0
    on = np.flatnonzero(np.abs(y) > 10 ** (-50 / 20))
    speech = (on[-1] - on[0]) / SR if len(on) else 0.0
    alone = len({n for n, *_ in j["long"]}) == j["long"][0][1]
    spans = []
    for n, of, _, letters in marks:
        a, b = (0.0, None) if of == 1 else (max(0.0, words[n][0] - 0.05), words[n][1] + 0.05)
        at = vowel(y, SR, a, b)
        if at:
            spans.append((at, (j["slot"] - speech) / len(marks) if alone else HOLD_LETTER * letters))
    more = sum(max(0.0, w) for _, w in spans)
    room = max(0.0, j["window"] - speech)
    if more < 0.05 or not room:
        return y, 0.0, 0.0
    y, added = held(y, SR, [(at, max(0.0, w) * min(1.0, room / more)) for at, w in spans])
    return y, added, round(max(0.0, min(more, room) - added), 3)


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
    """A take. A word written long goes to the model as the word: how long it is said is the take's time."""
    torch.manual_seed(seed)
    return np.asarray(tts.generate(text=unstretched(text, args.lang), language=LANG, ref_audio=ref[0], ref_text=ref[1],
                                   duration=dur, fade_duration=0.01)[0], dtype=np.float32).reshape(-1)


def make_voice(c, n):
    """A voice for a character, from a description: of 6 seeds the clear one closest to MADE_HZ. It speaks his own
    longest lines, so the clone hears the target language. Kept for the next runs. n: which made voice of his gender.
    -> (wav, its text)"""
    gender, age = MADE[c]
    slug = re.sub(r"[^a-z0-9]+", "_", c)[:40].strip("_")
    if not slug or not c.isascii():                                    # names in other letters: not one file for all
        slug = f"{slug or 'spk'}_{zlib.crc32(c.encode()):08x}"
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
    text = unstretched(text, args.lang)                               # the words the voice says, and is cloned with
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
    """Takes to try, in order: (sample name, sample, duration, seed). The line's own sample first, three times:
    another sample is another colour of the voice (its takes were 0.67 like the character's, the main sample's 0.82),
    so it comes only when three takes from the first were not clear."""
    refs, s0 = j["refs"], 10 * j["turn"]                              # voiced again by the editor: other seeds
    if refs[0][0] == "made":                                          # one sample: only the seed changes
        return [("made", refs[0][1], j["roomy"], s0 + seed) for seed in range(args.attempts)]
    first, rest = refs[0], refs[1:]
    limit = max(1, args.attempts + (2 if j["short"] else 0))          # short lines: cheap, and the most fragile
    tries = [(first[0], first[1], j["roomy"], s0 + seed) for seed in (0, 1, 2)]
    tries += [(name, ref, j["roomy"], s0) for name, ref in rest[:1]]
    if j["short"]:
        tries += [(first[0], first[1], j["roomy"], s0 + 3)] + [(name, ref, j["roomy"], s0 + 1) for name, ref in rest[:1]]
    tries += [(first[0], first[1], j["roomy"], s0 + 4 + n) for n in range(limit - len(tries))]  # one sample: more seeds
    return tries[:limit]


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
        y = toned(j["id"], y)
        if j["pitch"] != 1.0:                                         # the editor: this line higher or lower, by hand
            try:
                y = repitch(y, SR, j["pitch"])
            except Exception as e:
                print(f"  pitch of {j['id']} not moved by hand ({type(e).__name__}: {str(e)[:100]})", flush=True)
        if j["id"] in PHONE and (lows_db(y, SR) or 0.0) > THIN_DB - 5:  # cloned from a cut voice it can be thin
            y = on_phone(y, SR)                                       # already: cut twice it had 18 dB less than hers
        hyp, where = heard_words(y) if j["long"] else (heard(y), None)
        c, e = cer(j["text"], hyp), edge_misses(j["text"], hyp)
        fg = foreign(y)
        accent = fg is not None and fg > ACCENT_LOG10
        cry = cry or sq > 0
        takes.append(dict(ref=name, dur=round(dur, 2), cer=round(c, 3), edge_misses=e, heard=hyp[:200], foreign=fg,
                          squeak=sq, shift=step, moved=moved))
        short = 0.0
        if j["long"]:                                                 # after the check: Whisper writes a held vowel as
            try:                                                      # it likes ("НЕЕЕЕЕ..."); the words are the same
                y, takes[-1]["held"], short = drawn(j, y, where)
            except Exception as err:                                  # no Praat: the take as the model said it
                print(f"  vowel of {j['id']} not held ({type(err).__name__}: {str(err)[:100]})", flush=True)
        score = c + 0.1 * e + (0.1 + 0.05 * (fg - ACCENT_LOG10) if accent else 0)  # lost edge word 10 %, accent 10 %+
        score += (0.05 + 0.5 * sq if sq else 0) + 0.1 * abs(float(np.log2(step)))  # a pitch out of reach; a long step
        score += 0.3 * short                                          # a held vowel short of its line: 3 % for 0.1 s
        if best is None or score < best[5]:
            best = (c, y, name, dur, hyp, score, e, fg, sq)
        if c <= args.max_cer and not e and not accent and not cry and short < 0.1:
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
        heard=best[4][:200] if best else None, takes=takes, text=j["text"], recipe=j["recipe"],
        **({"say": said_as} if (said_as := unstretched(j["text"], args.lang)) != j["text"] else {}),  # the model's text
        gen_s=round(time.perf_counter() - t, 2), error=None if best else (takes[-1]["error"] if takes else "no take"),
    )


# The editor's takes: every voicing of a line by --only is kept as a version of it (versions/<id>.<n>.wav); the take
# the pipeline made is its first. The line's file is always the version in use.
VERSIONS = OUT / "versions"


def take_note(r, n):
    """What the editor shows of a take."""
    note = {k: r.get(k) for k in ("ref", "cer", "edge_misses", "heard", "audio_s", "text", "recipe", "squeak")}
    return {"n": n, **note, "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def versions_before(i, before):
    """The versions a line has before it is voiced again; its present take becomes the first when it has none."""
    notes = list((before or {}).get("versions") or [])
    if before and not notes and before.get("error") is None and (OUT / f"{i}.wav").exists():
        VERSIONS.mkdir(exist_ok=True)
        shutil.copyfile(OUT / f"{i}.wav", VERSIONS / f"{i}.1.wav")
        notes = [take_note(before, 1)]
    return notes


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
        out.append((f"native:{r['id']}", (str(q), unstretched(tr[r["id"]], args.lang))))
    return out


BYID = {x["id"]: x for x in lines}
BEST = {}
runs = {}
t1 = time.perf_counter()
for c in MADE:
    mine = [j for j in jobs if CHAR[j["id"]] == c]
    if mine and (not ONLY or any(j["id"] in ONLY for j in mine)):
        n = [k for k in MADE if MADE[k][0] == MADE[c][0]].index(c)
        ref = make_voice(c, n)
        made = librosa.load(ref[0], sr=SR, mono=True)[0]
        USUAL[c] = voice_pitch(made, SR) or MADE_HZ[MADE[c][0]][n % 3]
        TONE[c] = colour(made, SR)                                    # every take of his in the colour of his voice
        for j in mine:
            j["refs"] = [("made", ref)]


def clones_hz(x, c, texts):
    """The median pitch of clones of character c's main sample saying `texts` at their own pace (None: not
    measured)."""
    ref = sample_file(x, c, centre=True)
    hz = []
    for t in texts:
        try:
            hz.append(voice_pitch(synth(t, ref, None, 0), SR))
        except Exception:                                             # a model error: this text is not counted
            torch.cuda.empty_cache()
    hz = [h for h in hz if h]
    return float(np.median(hz)) if hz else None


def tune(c, mine):
    """Choose and move character c's main sample so that its clones speak at his speaking pitch (see TUNE_LINES).
    mine = his lines to voice. The result is kept in voices.json."""
    aim = wanted(None, USUAL.get(c), GENDER.get(c)) if USUAL.get(c) else None
    if not aim:
        return
    texts = [j["text"] for j in sorted(mine, key=lambda j: abs((natural_s(j["text"]) or j["base"]) - 3.0))[:TUNE_TEXTS]]
    far = lambda hz: abs(float(np.log2(aim / hz)))                    # noqa: E731
    seen = {}
    for x in SAMPLES[c]["mid"]:
        hz = clones_hz(x, c, texts)
        if hz:
            seen[x["id"]] = hz
            if far(hz) <= np.log2(TUNE_OK):
                break
    if not seen:
        return
    first = min(seen, key=lambda i: far(seen[i]))
    for i, hz in seen.items():                                        # every sample tried: towards where it should be
        if far(hz) > np.log2(TUNE_OK):
            was = MOVE.get(i) or centred(LINE_BY_ID[i], c)
            MOVE[i] = round(float(min(TUNE_MOST, max(1 / TUNE_MOST, was * aim / hz))), 3)
            SAMPLE_FILES.pop(i, None)
            if i == first:                                            # the chosen one is heard again: better, or back
                again = clones_hz(LINE_BY_ID[i], c, texts)
                if again and far(again) < far(hz):
                    seen[i] = again
                else:
                    MOVE[i] = was
                    SAMPLE_FILES.pop(i, None)
    SAMPLES[c]["mid"].sort(key=lambda x: x["id"] != first)
    TUNED[c] = dict(first=first, aim=round(aim, 1), clones={i: round(hz, 1) for i, hz in seen.items()})
    print(f"  voice of {c[:30]} tuned: sample {first}, its clones at {seen[first]:.0f} Hz for {aim:.0f}"
          + (f", moved x{MOVE[first]:.2f}" if MOVE.get(first, 1.0) != 1.0 else ""), flush=True)


def keep_voices():
    """Write voices.json: every character's samples, how each was moved, his speaking pitch and his colour."""
    for c, got in SAMPLES.items():
        ids = [x["id"] for r in ("mid", "high", "low") for x in got.get(r) or []]
        TUNED[c] = {**(TUNED.get(c) or {}), "mid": [x["id"] for x in got["mid"]],
                    "high": got["high"][0]["id"] if "high" in got else None,
                    "low": got["low"][0]["id"] if "low" in got else None,
                    "usual": USUAL.get(c), "tone": [round(float(v), 2) for v in TONE[c]] if c in TONE else None,
                    "move": {i: MOVE[i] for i in ids if i in MOVE}}
    VOICES.write_text(json.dumps(TUNED, ensure_ascii=False, indent=1))


for c in sorted(SAMPLES) if not ONLY else ():                         # the editor does not tune: its lines are few
    mine = [j for j in jobs if CHAR[j["id"]] == c and j["refs"][0][0].partition(":")[0] in ("mid", "high", "low")]
    if len(mine) >= TUNE_LINES and not (TUNED.get(c) or {}).get("first"):
        tune(c, mine)
        for j in mine:
            j["refs"] = samples_for(j["id"])
keep_voices()
redone, NOTES = 0, {}
for k, j in enumerate(jobs):
    p = OUT / f"{j['id']}.wav"
    prev = old.get(j["id"])
    if ONLY:
        if j["id"] not in ONLY:                                       # the editor voices its lines; the rest stay
            if prev:
                runs[j["id"]] = prev
            continue
        NOTES[j["id"]] = versions_before(j["id"], prev)
        j["turn"] = max([v["n"] for v in NOTES[j["id"]]], default=0)
        prev = None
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
    if ONLY:                                                          # the editor's page shows how far it is
        print(f"@@done {redone}/{len(ONLY)}", flush=True)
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
    # ... but not a line whose clip a person chose: it is that clip's voice he asked for, and the character's own lines
    # are another one (2026-12-29: a line given the voice of one clip came out in the voice of two other lines)
    refs = [] if j["id"] in PICKED_HZ else native_refs(j)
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
if args.voiceprint_python and not ONLY:                               # the editor: the person judges the voice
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
        odd = [i for i in ids if sims[i] < VOICE_OUTLIER and i not in PICKED_HZ]  # a chosen clip: its voice stays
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
            refs.append((f"anchor:{a}", (str(q), unstretched(tr[a], args.lang))))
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

for i, notes in NOTES.items():                                        # the takes just made: the newest versions
    r = runs.get(i)
    if r and r.get("error") is None:
        r["version"] = max([v["n"] for v in notes], default=0) + 1
        VERSIONS.mkdir(exist_ok=True)
        shutil.copyfile(OUT / f"{i}.wav", VERSIONS / f"{i}.{r['version']}.wav")
        r["versions"] = notes + [take_note(r, r["version"])]
    elif old.get(i) and old[i].get("error") is None:                  # nothing came out: the line keeps its take
        runs[i] = {**old[i], "versions": notes, "again_error": (r or {}).get("error") or "no take"}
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
    shelved={i: r for i, r in old.items() if i not in runs and r.get("error") is None},  # takes of lines not voiced now
    gen_s=round(time.perf_counter() - t1, 1),
    samples={c: {r: [x["id"] for x in xs] for r, xs in got.items()} for c, got in SAMPLES.items()},
    tuned={c: v["first"] for c, v in TUNED.items() if v.get("first")},
    # a job voiced before 2026-12-26: the six clips of each character its takes still say they were cloned from
    **({"speaker_refs": _before["speaker_refs"]} if _before.get("speaker_refs") else {}),
    runs=sorted(runs.values(), key=lambda r: r["id"]),
)
(OUT / "runs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print({k: v for k, v in info.items() if k not in ("runs", "samples", "shelved", "tuned")})
