"""All lines of an episode for dubbing (not a test sample): utterances from the working transcript (Ovoz words +
3D-Speaker CAM++ overlap1s speakers, speaker_words_ovoz.json), the same rule as dub_candidates.py - one speaker's words
with gaps < 0.8 s, split at . ? ! once >= 4 s long (and at the next sentence end past 15 s). Each line gets the
emotion heard (emotion2vec+ large on the Demucs voice stem) and scene context; each speaker gets the median pitch, a
gender guess from it and the amount of speech.
Lines longer than 20 s are also cut at the longest pause. Chinese words are joined without spaces.
Usage: dub_episode_lines.py <run name> [out dir] [--words speaker_words json] [--lang uz]
       (env: envs/dub; needs scripts/episode_prep.sh first; stems in <out>/stems)
-> <out>/manifest.json in the test-set manifest format (dub_translate_scene.py reads it); out = dub_eval/<run>.
Text of a line: text_src (+ text_uz for Uzbek, the older key)."""
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import argparse  # noqa: E402

from dub_gaps import plausible_end  # noqa: E402

B = Path.home() / "stt_bench"
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("out", nargs="?", default="")
ap.add_argument("--words", default="", help="speaker words json (default: the run's overlap1s speaker_words_ovoz.json)")
ap.add_argument("--lang", default="uz", help="language of the episode")
args = ap.parse_args()
RUN = args.run
R = B / "runs" / RUN
OUT = Path(args.out) if args.out else B / "dub_eval" / RUN
WORDS = Path(args.words) if args.words else R / "diar_results/offline/3D-Speaker__campp__overlap1s/speaker_words_ovoz.json"
JOIN = "" if args.lang == "zh" else " "
ow = sorted((w for w in json.loads(WORDS.read_text()) if w.get("word", "").strip()), key=lambda w: w["start"])


for w in ow:
    w["end"] = plausible_end(w)

utts, cur = [], []
for w in ow:
    if cur:
        p = cur[-1]
        dur = p["end"] - cur[0]["start"]
        end_sent = p["word"].rstrip()[-1:] in ".?!。？！؟…"
        # a scrap of a sentence ("Sizga ... rangli hayot tilayman") waits for the rest of it: voiced alone it was
        # translated twice ("Вам. Желаю вам яркой жизни.", 2026-12-22)
        pause = 1.2 if dur < 0.8 and p["word"].rstrip()[-1:] not in ",.?!。？！؟…" else 0.8
        if (w["speaker"] != p["speaker"] or bool(w.get("song")) != bool(p.get("song"))
                or w["start"] - p["end"] >= pause
                or (end_sent and dur >= 4.0 and w["start"] - p["end"] >= 0.3) or (end_sent and dur >= 15.0)):
            utts.append(cur)
            cur = []
    cur.append(w)
utts.append(cur)


def cut_long(u, limit=20.0):
    """A line longer than limit seconds is cut at its longest pause (recursively)."""
    if u[-1]["end"] - u[0]["start"] <= limit or len(u) < 2:
        return [u]
    k = max(range(1, len(u)), key=lambda i: u[i]["start"] - u[i - 1]["end"])
    return cut_long(u[:k], limit) + cut_long(u[k:], limit)


utts = [v for u in utts if u for v in cut_long(u)]


def whole_word(u):
    """A short cry that is a sentence of its own ("Yoʻq," "Nima?"), not a scrap ("A.", "on"). 2026-12-23: 0.16 s long
    by the ASR's word times, three "No!" of a kidnapped woman got no line - muted, and nobody dubbed them."""
    text = JOIN.join(w["word"].strip() for w in u)
    return len(re.sub(r"\W", "", text)) >= 2 and text[-1:] in ",.?!。，？！؟…"


for n, u in enumerate(utts):                              # its word times are too short to say it in: up to 0.3 s
    if u[-1]["end"] - u[0]["start"] < 0.2 and whole_word(u):
        nxt = utts[n + 1][0]["start"] if n + 1 < len(utts) else float("inf")
        u[-1]["end"] = max(u[-1]["end"], min(u[0]["start"] + 0.3, nxt - 0.02))
utts = [u for u in utts if u[-1]["end"] - u[0]["start"] >= 0.2 or whole_word(u)]


def ctx(us):
    return " ".join(f"{u[0]['speaker'][-2:]}:" + JOIN.join(w["word"] for w in u) for u in us)


voc, sr = sf.read(str(OUT / "stems/vocals_16k.wav"), dtype="float32")
assert sr == 16000
from funasr import AutoModel  # noqa: E402

# the downloaded copy when there is one: the ModelScope id makes every run ask modelscope.cn first
EMO_LOCAL = Path.home() / ".cache/modelscope/hub/models/iic/emotion2vec_plus_large"
EMO_MODEL = str(EMO_LOCAL) if (EMO_LOCAL / "configuration.json").exists() else "iic/emotion2vec_plus_large"

t0 = time.perf_counter()
emo = AutoModel(model=EMO_MODEL, hub="ms", disable_update=True, device="cuda")
lines = []
for n, u in enumerate(utts):
    s, e = float(u[0]["start"]), float(u[-1]["end"])
    a, b = max(0.0, s - 0.1), e + 0.15
    r = emo.generate(voc[int(a * sr):int(b * sr)], granularity="utterance", disable_pbar=True)[0]
    probs = {k.split("/")[-1]: round(float(v), 3) for k, v in zip(r["labels"], r["scores"])}
    top = max(probs, key=probs.get)
    text = JOIN.join(w["word"] for w in u)
    lines.append(dict(id=f"L{n + 1:03d}", speaker=u[0]["speaker"], start=round(s, 3), end=round(e, 3),
                      dur=round(e - s, 2), text_src=text, **({"text_uz": text} if args.lang == "uz" else {}),
                      n_words=len(u), **({"song": True} if u[0].get("song") else {}),
                      **({"read": True} if 2 * sum(bool(w.get("read")) for w in u) >= len(u) else {}),
                      emotion=top, emotion_score=probs[top], emotion_probs=probs,
                      context_before=ctx(utts[max(0, n - 3):n]), context_after=ctx(utts[n + 1:n + 2])))
print(f"{len(lines)} lines, emotions in {time.perf_counter() - t0:.0f} s:",
      Counter(x["emotion"] for x in lines).most_common())

# speakers: speech amount, median pitch on up to 40 s of their longest lines (voice stem), gender guess
by = defaultdict(list)
for x in lines:
    by[x["speaker"]].append(x)
for spk, xs in by.items():                                # how a character speaks, not how he sings
    by[spk] = [x for x in xs if not x.get("song")] or xs
speakers = {}
for spk, xs in sorted(by.items(), key=lambda kv: -sum(x["dur"] for x in kv[1])):
    f0s, took = [], 0.0
    for x in sorted(xs, key=lambda x: -x["dur"]):
        if took >= 40:
            break
        y = voc[int(x["start"] * sr):int(x["end"] * sr)]
        f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=450, sr=sr)
        f0s += list(f0[vflag & ~np.isnan(f0)])
        took += x["dur"]
    med = float(np.median(f0s)) if f0s else None
    speakers[spk] = dict(lines=len(xs), speech_s=round(sum(x["dur"] for x in xs), 1),
                         words=sum(x["n_words"] for x in xs), median_f0_hz=round(med, 1) if med else None,
                         gender_guess=None if med is None else ("male" if med < 165 else "female"))
    print(spk, speakers[spk])

clip = json.loads((R / "content/clip.json").read_text()) if (R / "content/clip.json").exists() else {}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "manifest.json").write_text(json.dumps(dict(
    name=RUN, created=time.strftime("%Y-%m-%d %H:%M"), kind="full episode (all lines)", lang=args.lang,
    source=dict(episode=clip.get("title"), audio=str(R / "content"), transcript=str(WORDS.relative_to(B)),
                voice_separation="Demucs htdemucs_ft -> stems/", emotion_model="emotion2vec_plus_large (9 classes)"),
    rules="utterance = one speaker's words with gaps < 0.8 s, split at . ? ! once >= 4 s (always past 15 s), "
          "lines > 20 s cut at the longest pause",
    speakers=speakers, lines=lines), ensure_ascii=False, indent=1))
print("->", OUT / "manifest.json")
