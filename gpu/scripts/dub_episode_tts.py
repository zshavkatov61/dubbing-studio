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
Check: Whisper large-v3-turbo transcribes each generated line; CER against the text, and the first and the last word
must be heard (a short first word lost changes CER by a few % only). A take that fails is generated again (another
reference, more time if the gap allows, a new seed) and the best take is kept.
Non-verbal lines (only "о-о-о", "э-э", "ах", ... in the translation): not voiced - the mix keeps the original sound
there (TTS reads them as letters and Whisper hallucinates on them).
2026-12-04, comedy episode: short lines from one noisy speaker reference had CER 0.55 (44 of 65 unclear).
Resumable: lines already voiced and checked are kept; lines voiced by an older version (no check) are checked first
and redone only if unclear.
Usage: dub_episode_tts.py <set dir> <lang> [--translations translate_<tag>_log.json] [--limit N]   (env: envs/omnivoice)
-> <set>/tts/<lang>/<Lxxx>.wav (24 kHz) + <set>/tts/<lang>/runs.json (per line: reference, duration, CER, attempts)"""
import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dub_text import RATE, units  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("--translations", default="", help="translate_<tag>_log.json (default: the newest one in the set)")
ap.add_argument("--min-ref", type=float, default=2.0, help="shorter lines are voiced from a speaker reference")
ap.add_argument("--max-cer", type=float, default=0.15, help="a take less clear than this is generated again")
ap.add_argument("--attempts", type=int, default=3, help="takes per line at most")
ap.add_argument("--limit", type=int, default=0)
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


def clip(x, lead=0.15, tail=0.3, fade=0.01):
    """The line's voice as a reference: silence before and after, 10 ms fades at the cut points."""
    a, b = span(x)
    y = voc[a:b].copy()
    f = min(len(y) // 2, int(fade * SR_IN))
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return np.concatenate([np.zeros(int(lead * SR_IN), np.float32), y, np.zeros(int(tail * SR_IN), np.float32)])


# Non-verbal: the line is only held sounds ("о-о-о", "ну-у-у", "ха-ха") and interjections ("э", "хм", "ах", "ой") -
# the original sound is kept instead. A lone "а" / "и" / "я" is a word ("А?", "И я!"), so it is voiced.
INTERJ = re.compile(r"^(?:э+|м+|хм+|ах|ох|эх|ух|ой|ай|oh+|ah+|uh+|um+|hm+)$")
HELD = re.compile(r"^(?:[аоуэыеияюaeiouy]+|ну|ха|хе|хи|ho|ha|he)$")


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


# speaker references: their cleanest lines of 2.5-10 s (most voice over background, longer is better up to 8 s)
REFS = {}
for spk in m["speakers"]:
    xs = [x for x in lines if x["speaker"] == spk and 2.5 <= x["dur"] <= 10.0]
    if not xs:
        xs = sorted((x for x in lines if x["speaker"] == spk), key=lambda x: -x["dur"])[:1]
    ranked = sorted(xs, key=lambda x: -(snr_db(x) + 2.0 * min(x["dur"], 8.0)))[:3]
    REFS[spk] = []
    for n, x in enumerate(ranked):
        p = OUT.parent / "refs" / f"{spk}_{n}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, clip(x), SR_IN)
        REFS[spk].append((str(p), x[src_key], x["id"]))


def natural_s(text):
    """How long the text takes at OmniVoice's own speaking rate (no rate known: None)."""
    u = units(text, args.lang)
    return u / RATE[args.lang] if u and args.lang in RATE else None


jobs, kept = [], []
for i, x in enumerate(lines[: args.limit or None]):
    if x["id"] not in tr:
        continue
    nxt = next((y["start"] for y in lines[i + 1:] if y["start"] > x["start"] + 0.05), x["end"] + 3.0)
    window = max(x["dur"], nxt - x["start"] - 0.08)                 # until the next line starts
    if non_verbal(tr[x["id"]]):
        kept.append(x["id"])
        continue
    need = natural_s(tr[x["id"]]) or x["dur"]
    base = max(0.8, x["dur"])                                        # 2 words in 0.6 s came out garbled
    roomy = max(0.8, min(window, max(base, need)))                   # more time when the text needs it and it fits
    refs = []
    if x["dur"] >= args.min_ref and snr_db(x) > 3.0:                  # the line's own voice and emotion, if clean
        p = OUT.parent / "linerefs" / f"{x['id']}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, clip(x), SR_IN)                                  # always: older runs cut it without silence
        refs.append(("line", (str(p), x[src_key])))
    refs += [(f"speaker{n}", r[:2]) for n, r in enumerate(REFS.get(x["speaker"], []))]
    if not refs:
        continue
    jobs.append(dict(id=x["id"], text=tr[x["id"]], refs=refs, base=base, roomy=roomy, window=round(window, 2)))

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
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", torch_dtype=torch.float16,
               device="cuda:0")
WL = {"ru": "russian", "en": "english", "uz": "uzbek", "kk": "kazakh", "tr": "turkish", "zh": "chinese",
      "ar": "arabic", "es": "spanish", "fr": "french", "de": "german", "hi": "hindi"}
print(f"OmniVoice + Whisper loaded in {time.perf_counter() - t0:.1f} s", flush=True)
HALLUCINATION = re.compile(r"(?i)субтитр|редактор субтитров|dimatorzok|amara\.org|subtitles by|thanks for watching")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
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

    def words(s):
        return [w for w in re.findall(r"\w+", s.lower().replace("ё", "е")) if not FILLER.match(w)]

    def same(a, b):
        return a[:3] == b[:3] or (a.isdigit() != b.isdigit()) or SequenceMatcher(None, a, b).ratio() >= 0.6

    t, h = words(ref), words(hyp)
    if not t or not h:
        return 0
    return int(not same(t[0], h[0])) + int(not same(t[-1], h[-1]))


def heard(y):
    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000) if SR != 16000 else y
    return asr({"raw": y16, "sampling_rate": 16000},
               generate_kwargs={"language": WL.get(args.lang, args.lang), "task": "transcribe"})["text"].strip()


def synth(text, ref, dur, seed):
    torch.manual_seed(seed)
    return np.asarray(tts.generate(text=text, language=LANG, ref_audio=ref[0], ref_text=ref[1], duration=dur,
                                   fade_duration=0.01)[0], dtype=np.float32).reshape(-1)


def plan(j):
    """Takes to try, in order: (reference name, reference, duration, seed)."""
    refs = j["refs"]
    first = refs[0]
    tries = [(first[0], first[1], j["base"] if first[0] == "line" else j["roomy"], 0)]
    for name, ref in refs[1:]:                                        # other (clean) references, with room to speak
        tries.append((name, ref, j["roomy"], 0))
    tries.append((first[0], first[1], j["roomy"], 1))                 # same voice, more time, another seed
    return tries[: max(1, args.attempts)]


runs = {}
t1 = time.perf_counter()
redone = 0
for k, j in enumerate(jobs):
    p = OUT / f"{j['id']}.wav"
    prev = old.get(j["id"])
    if p.exists() and prev and prev.get("error") is None and prev.get("edge_misses") is not None:
        if prev.get("cer") is not None and prev["cer"] <= args.max_cer and not prev["edge_misses"]:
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
    best, takes = None, []
    for name, ref, dur, seed in plan(j):
        try:
            y = synth(j["text"], ref, dur, seed)
        except Exception as e:                                        # OOM / model error: next take
            takes.append(dict(ref=name, dur=round(dur, 2), error=f"{type(e).__name__}: {e}"[:200]))
            torch.cuda.empty_cache()
            continue
        if not len(y):
            takes.append(dict(ref=name, dur=round(dur, 2), error="empty output"))
            continue
        hyp = heard(y)
        c, e = cer(j["text"], hyp), edge_misses(j["text"], hyp)
        takes.append(dict(ref=name, dur=round(dur, 2), cer=round(c, 3), edge_misses=e, heard=hyp[:200]))
        score = c + 0.1 * e                                           # a lost first / last word counts as 10 %
        if best is None or score < best[5]:
            best = (c, y, name, dur, hyp, score, e)
        if c <= args.max_cer and not e:
            break
    if best is not None:
        sf.write(p, best[1], SR)
    runs[j["id"]] = dict(
        id=j["id"], ref=best[2] if best else None, dur=round(best[3], 2) if best else None,
        audio_s=round(len(best[1]) / SR, 2) if best else 0, slot_s=j["base"], window_s=j["window"],
        cer=round(best[0], 3) if best else None, edge_misses=best[6] if best else None,
        heard=best[4][:200] if best else None, takes=takes,
        gen_s=round(time.perf_counter() - t, 2), error=None if best else (takes[-1]["error"] if takes else "no take"),
    )
    if k % 25 == 0 or not best or best[0] > args.max_cer:
        r = runs[j["id"]]
        print(f"  {k + 1}/{len(jobs)} {j['id']} ref={r['ref']} cer={r['cer']} takes={len(takes)} "
              f"dur={r['dur']}/{j['base']}s", flush=True)

cers = [r["cer"] for r in runs.values() if r.get("cer") is not None]
info = dict(
    lang=args.lang, translations=TR.name, sample_rate=SR, lines=len(jobs),
    voiced=sum(1 for r in runs.values() if r.get("error") is None), failed=[r["id"] for r in runs.values() if r.get("error")],
    redone=redone, max_cer=args.max_cer, cer_median=round(float(np.median(cers)), 3) if cers else None,
    unclear=[r["id"] for r in runs.values() if r.get("cer") is not None and (r["cer"] > args.max_cer
                                                                             or r.get("edge_misses"))],
    kept_original=kept,
    gen_s=round(time.perf_counter() - t1, 1), speaker_refs={k: [r[2] for r in v] for k, v in REFS.items()},
    runs=sorted(runs.values(), key=lambda r: r["id"]),
)
(OUT / "runs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print({k: v for k, v in info.items() if k not in ("runs", "speaker_refs")})
