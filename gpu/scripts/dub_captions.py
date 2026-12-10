"""The "by the video's captions" version of a job (job.use_captions): the site's captions in the source language
(YouTube json3 with word timings, downloaded by the fetch step) become the lines' text. Each caption word goes to the
line whose time span (+-0.25 s) holds it (the nearest one when spans overlap); a line keeps our ASR text when no
caption word falls in it. Our ASR text stays as text_asr and, where it differs, as text_alt - the translator sees it
as the other hearing. ">>" (a speaker-change mark) is dropped.
2026-12-09, an anime episode: YouTube's automatic captions had "Human must die. I will kill you all." where our ASR
heard "Power! Power! Stop! I'm in power!", and "summoned me king of the dead shadow art", "bid you farewell".
Usage: dub_captions.py <set dir> <captions.<lang>.json3>   (stdlib only) -> manifest.json updated"""
import json
import re
import sys
import unicodedata
from pathlib import Path

D, cap = Path(sys.argv[1]), Path(sys.argv[2])
EDGE = 0.25
m = json.loads((D / "manifest.json").read_text())
words = []
for ev in json.loads(cap.read_text()).get("events", []):
    t0 = ev.get("tStartMs", 0)
    for s in ev.get("segs") or []:
        w = (s.get("utf8") or "").replace(">>", " ").strip()
        if w:
            words.append(((t0 + s.get("tOffsetMs", 0)) / 1000, w))


def norm(s):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", s.lower()))


lines = sorted(m["lines"], key=lambda x: x["start"])
got = {x["id"]: [] for x in lines}
for t, w in words:
    inside = [x for x in lines if x["start"] - EDGE <= t <= x["end"] + EDGE]
    if inside:
        x = min(inside, key=lambda x: abs(t - (x["start"] + x["end"]) / 2))
        got[x["id"]].append(w)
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
info = json.loads((cap.parent / "captions.json").read_text()) if (cap.parent / "captions.json").exists() else {}
m["captions"] = dict(file=cap.name, words=len(words), lines_changed=changed, **info)
tmp = D / "manifest.json.tmp"
tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1))
tmp.replace(D / "manifest.json")
print(f"captions: {len(words)} words; {changed} of {len(m['lines'])} lines now read as the captions say")
