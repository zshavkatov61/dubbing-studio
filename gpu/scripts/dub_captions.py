"""The "by the video's captions" version of a job (job.use_captions): the site's captions in the source language
(YouTube json3 with word timings, downloaded by the fetch step) become the lines' text. Each caption word goes to the
line whose time span (+-0.25 s) holds it (the nearest one when spans overlap); a line keeps our ASR text when no
caption word falls in it. Our ASR text stays as text_asr and, where it differs, as text_alt - the translator sees it
as the other hearing. Sound tags ("[music]", "[applause]") are dropped.
New lines: caption words that fall in no line at all (our recognition missed the whole phrase) become lines of their
own - runs of 2+ words with gaps < 0.8 s, cut at ">>" (the captions' speaker change; "Heat." = music) - with the
speaker of the diarization turn under them (else the nearest line's) and the emotion heard there (emotion2vec+ on
the voice stem).
2026-12-09, an anime episode: YouTube's automatic captions had "Human must die. I will kill you all." where our ASR
heard "Power! Power! Stop! I'm in power!"; 2026-12-10: the captions version of the same episode had no such line at
all (the original had none there), so the phrase was lost in both versions.
Usage: dub_captions.py <set dir> <captions.<lang>.json3> [--rttm diarization.rttm]   (env: envs/dub)
-> manifest.json updated"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("captions")
ap.add_argument("--rttm", default="", help="the diarization's turns: the speaker of a new line")
args = ap.parse_args()
D, cap = Path(args.set_dir), Path(args.captions)
EDGE = 0.25         # a caption word this close to a line belongs to it
RUN_GAP = 0.8       # caption words closer than this make one new line
WORD_S = 0.45       # how long the last word of a new line is taken to last (captions give start times only)
INTERJ = re.compile(r"^(?:o|oh|ah|a|uh|um|hm|m|mhm|huh|ha|hah|heh|ho|ugh|argh|whoa|wow|ow|eh|er|hey|yeah)$")
# YouTube's automatic captions write music as "Heat." (2026-12-10: three such "lines" in one anime episode)
MUSIC = {"heat"}
MIN_WORDS = 2       # a new line needs this many real words: one stray word is more often noise than a missed line

m = json.loads((D / "manifest.json").read_text())
words = []  # (start s, word, a speaker change before it)
for ev in json.loads(cap.read_text()).get("events", []):
    t0 = ev.get("tStartMs", 0)
    turn = False
    for s in ev.get("segs") or []:
        raw = s.get("utf8") or ""
        if ">>" in raw:
            turn = True
        for w in re.sub(r"\[[^\]]*\]", " ", raw.replace(">>", " ")).split():
            words.append(((t0 + s.get("tOffsetMs", 0)) / 1000, w, turn))
            turn = False
words.sort(key=lambda x: x[0])


def norm(s):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", s.lower()))


lines = sorted(m["lines"], key=lambda x: x["start"])
got = {x["id"]: [] for x in lines}
loose = []  # caption words in no line
for k, (t, w, turn) in enumerate(words):
    inside = [x for x in lines if x["start"] - EDGE <= t <= x["end"] + EDGE]
    if inside:
        x = min(inside, key=lambda x: abs(t - (x["start"] + x["end"]) / 2))
        got[x["id"]].append(w)
    else:
        loose.append(k)
changed = 0
for x in m["lines"]:
    asr = x.get("text_asr") or x.get("text_src") or x.get("text_uz") or ""
    text = re.sub(r"\s+", " ", " ".join(got[x["id"]])).strip()
    x["text_asr"] = asr
    if not text:
        continue
    x["text_src"] = text
    if "text_uz" in x:
        x["text_uz"] = text
    if norm(text) != norm(asr):
        x["text_alt"] = asr
        changed += 1
        print(f"  {x['id']}: {asr[:55]!r} -> {text[:55]!r}", flush=True)

# ---- new lines from the captions' words that fell in no line
groups = []
for k in loose:
    t, w, turn = words[k]
    if groups and not turn and k - 1 == groups[-1][-1] and t - words[k - 1][0] < RUN_GAP:
        groups[-1].append(k)
    else:
        groups.append([k])
groups = [g for g in groups if sum(1 for k in g if norm(words[k][1]) not in MUSIC) >= MIN_WORDS
          and not all(INTERJ.match(norm(words[k][1])) or norm(words[k][1]) in MUSIC for k in g)]


def word_end(k):
    nxt = words[k + 1][0] if k + 1 < len(words) else words[k][0] + WORD_S
    return min(words[k][0] + WORD_S, nxt - 0.02)


turns = []
if args.rttm and Path(args.rttm).exists():
    for row in Path(args.rttm).read_text().splitlines():
        p = row.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            turns.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
known = set(m.get("speakers") or {}) | {x["speaker"] for x in lines}


def speaker_at(s, e):
    """The diarization turn under the new line (most overlap); else the nearest line's speaker."""
    best = max(((min(e, b) - max(s, a), spk) for a, b, spk in turns if spk in known), default=(0.0, None))
    if best[0] > 0:
        return best[1]
    near = min(lines, key=lambda x: max(x["start"] - e, s - x["end"], 0.0))
    return near["speaker"]


added = []
if groups:
    import soundfile as sf
    from funasr import AutoModel

    emo_local = Path.home() / ".cache/modelscope/hub/models/iic/emotion2vec_plus_large"  # no modelscope.cn call
    EMO_MODEL = str(emo_local) if (emo_local / "configuration.json").exists() else "iic/emotion2vec_plus_large"

    voc, sr = sf.read(str(D / "stems/vocals_16k.wav"), dtype="float32")
    emo = AutoModel(model=EMO_MODEL, hub="ms", disable_update=True, device="cuda")
    n = max((int(x["id"][1:]) for x in m["lines"] if re.fullmatch(r"L\d+", x["id"])), default=0)
    for g in groups:
        s, e = max(0.0, words[g[0]][0] - 0.05), word_end(g[-1])
        nxt = [x["start"] for x in lines if x["start"] > s]
        if nxt:
            e = min(e, min(nxt) - 0.05)
        if e - s < 0.2:
            continue
        r = emo.generate(voc[int(max(0.0, s - 0.1) * sr):int((e + 0.15) * sr)], granularity="utterance",
                         disable_pbar=True)[0]
        probs = {k.split("/")[-1]: round(float(v), 3) for k, v in zip(r["labels"], r["scores"])}
        top = max(probs, key=probs.get)
        text = " ".join(words[k][1] for k in g)
        n += 1
        x = dict(id=f"L{n:03d}", speaker=speaker_at(s, e), start=round(s, 3), end=round(e, 3), dur=round(e - s, 2),
                 text_src=text, **({"text_uz": text} if m.get("lang") == "uz" else {}), n_words=len(g), emotion=top,
                 emotion_score=probs[top], emotion_probs=probs, text_asr="", from_captions=True)
        added.append(x)
        print(f"  new {x['id']} {s:.2f}-{e:.2f} {x['speaker']}: {text[:70]!r}", flush=True)
    if added:
        m["lines"] = sorted(m["lines"] + added, key=lambda x: x["start"])
        ls = m["lines"]
        for i, x in enumerate(ls):  # the new lines' scene context, as the line builder gives it
            if x.get("from_captions"):
                ctx = lambda us: " ".join(f"{u['speaker'][-2:]}:{u['text_src']}" for u in us)  # noqa: E731
                x["context_before"], x["context_after"] = ctx(ls[max(0, i - 3):i]), ctx(ls[i + 1:i + 2])

info = json.loads((cap.parent / "captions.json").read_text()) if (cap.parent / "captions.json").exists() else {}
m["captions"] = dict(file=cap.name, words=len(words), lines_changed=changed, lines_added=len(added), **info)
tmp = D / "manifest.json.tmp"
tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1))
tmp.replace(D / "manifest.json")
print(f"captions: {len(words)} words; {changed} of {len(lines)} lines now read as the captions say; "
      f"{len(added)} new lines where our recognition had none")
