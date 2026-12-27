"""The studio's steps on a part of a finished episode, for the editor (backend/apps/dubbing/editing.py, the request
"redo"): a stretch marked on the timeline, or the lines named, go through recognition, the choice of who speaks,
translation and voicing again. The heavy work is the pipeline's own scripts, run by the editor's worker between these
calls (who speaks: dub_who.py); here the part is cut out for them and what they made becomes a change of the
person's edits (dub_edits.py):

  cut    (--start S --end E | --lines a,b) --audio <16 kHz wav> [--most 600]
         the stretch as an item the recognition scripts take (asr_words*.py): <work>/audio_16k.wav, segments.json.
         It grows to the ends of the lines that have their middle in it, so each of them is heard whole. Lines
         named are heard by themselves: only their own sound is cut out, one piece after another (they may be
         minutes apart, and what is said between them was not asked about)
  heard  (--start S --end E | --lines a,b) [--src uz]
         the words recognised there (<work>/words_*.json), as pieces: the words heard in each line that stands
         there, and what is said where no line stood (a stretch only) -> <work>/phrases.json
  lines  (--start S --end E | --lines a,b)
         -> <work>/delta.json: a line that stands there keeps its bounds, its character, its translation and its
         takes and gets the words heard in it now (no edit when they are the same, none when nothing is heard in it
         this time); words where no line stood are new lines (ids R001, R002 ...), said by whoever speaks next to
         them until dub_who.py decides it from the script. Nothing is taken away: a line that should not be there
         is removed by hand. For lines named nothing is added: they alone get their words
  target (--lines a,b | --start S --end E) --for translate|voice
         -> <work>/target.json: the ids of the lines that step is for
  texts  --new translations_editor_<lang>.json
         -> <work>/delta.json: the new words of the lines of target.json

A delta is {"lines": {id: {key: value | null}}, "added": {id: {...} | null}, "counts": {...}}: null takes a key (or an
added line) away; the worker lays it over the edits as they are by then (the person may have gone on working).
The lines of a stretch are those whose middle is in it: of their original words for `cut`, `heard` and `lines` (they
are about the original sound), of where their dub sits for `translate` and `voice` (what the timeline shows).

Usage: dub_redo.py <action> <set> <lang> <work dir> [--edits edits_<lang>.json] [--translations translate_glm_<lang>_log.json] ...
(env: envs/dub)"""
import argparse
import json
import re
from pathlib import Path

import dub_edits
import numpy as np
import soundfile as sf
from dub_gaps import plausible_end

SR = 16000
PAD = 0.25            # s of sound kept around the stretch for the recognition (vad_segment.py pads its chunks the same)
CHUNK = 24.0          # s: the CTC models take under 25 s at once
END = ".?!。？！؟…"

ap = argparse.ArgumentParser()
ap.add_argument("action", choices=("cut", "heard", "lines", "target", "texts"))
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("work")
ap.add_argument("--edits", default="")
ap.add_argument("--translations", default="", help="the pipeline's translation log (the words a line has without edits)")
ap.add_argument("--start", type=float, default=None)
ap.add_argument("--end", type=float, default=None)
ap.add_argument("--lines", default="")
ap.add_argument("--audio", default="")
ap.add_argument("--most", type=float, default=0.0, help="cut: at most this many s of sound at once (0: any)")
ap.add_argument("--src", default="uz")
ap.add_argument("--for", dest="step", default="translate", choices=("translate", "voice"))
ap.add_argument("--new", default="")
args = ap.parse_args()
D, LANG, W = Path(args.set_dir), args.lang, Path(args.work)
W.mkdir(parents=True, exist_ok=True)
JOIN = "" if args.src == "zh" else " "


def load(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def save(name, data):
    (W / name).write_text(json.dumps(data, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------- the episode
m = json.loads((D / "manifest.json").read_text())
EDITS = dub_edits.load(args.edits)
log = load(args.translations, {}) if args.translations else {}
base = {r["id"]: r["text"] for r in log.get("results") or [] if r.get("lang") == LANG and r.get("text")}
lines, tr = dub_edits.apply(sorted(m["lines"], key=lambda x: x["start"]), base, EDITS, untranslated=True)
BY_ID = {x["id"]: x for x in lines}
before = {x["id"]: x for x in m["lines"]}
ROLES = dub_edits.roles(load(D / "roles.json", {}), EDITS)
people, OF = dub_edits.cast(lines, ROLES)


def part(dub=False):
    """The lines the request is about: the ones named, or those of the stretch."""
    if args.lines:
        ids = set(args.lines.split(","))
        return [x for x in lines if x["id"] in ids and not x.get("hidden")]
    return dub_edits.inside(lines, args.start, args.end, dub=dub)


def text_of(words):
    return JOIN.join(w["word"] for w in words)


def plain(text):
    return re.sub(r"[\W_]+", "", text.lower())


# ---------------------------------------------------------------------------------------------- cut
def quiet_cuts(y):
    """A piece of sound as chunks the CTC models take: a long one is cut where it is quietest, 14-24 s on."""
    hop = SR // 50
    n = len(y) // hop
    level = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12) if n else np.zeros(0)
    chunks, t, length = [], 0.0, len(y) / SR
    while length - t > CHUNK:
        a, b = int((t + 14) * 50), int((t + CHUNK) * 50)
        calm = np.convolve(level[a:b], np.ones(10) / 10, mode="valid")       # 0.2 s windows
        at = (a + int(np.argmin(calm)) + 5) / 50
        chunks.append((t, at))
        t = at
    chunks.append((t, length))
    return chunks


if args.action == "cut":
    old = part()
    total = sf.info(args.audio).duration
    if args.lines:
        # lines named are heard by themselves: only their own sound, a piece for each (one for those that touch)
        if not old:
            raise SystemExit("none of the lines named stands in the episode")
        lo, hi = min(x["start"] for x in old), max(x["end"] for x in old)
        spans = []
        for x in sorted(old, key=lambda x: x["start"]):
            a, b = max(0.0, x["start"] - PAD), min(total, x["end"] + PAD)
            if spans and a <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
    else:
        # a line is heard whole: the stretch grows to the ends of the lines whose middle is in it (marked across a
        # line, only half of its words would come back)
        lo, hi = min([args.start] + [x["start"] for x in old]), max([args.end] + [x["end"] for x in old])
        spans = [[max(0.0, lo - PAD), min(total, hi + PAD)]]
    asked = sum(b - a for a, b in spans)
    if args.most and asked > args.most + 2 * PAD:
        raise SystemExit(f"{asked:.0f} s of sound to recognise: at most {args.most:.0f} s at once, pick fewer lines")
    sound, chunks, pieces, at = [], [], [], 0.0
    for s, e in spans:
        y, sr = sf.read(args.audio, start=int(s * SR), stop=int(e * SR), dtype="float32", always_2d=True)
        assert sr == SR, f"expected 16 kHz, got {sr}"
        y = y.mean(1)
        chunks += [(at + a, at + b) for a, b in quiet_cuts(y)]
        pieces.append([round(at, 3), round(s, 3)])           # where the piece is in the cut sound, and in the episode
        sound.append(y)
        at += len(y) / SR
    for stale in W.glob("words_*.json"):                     # of an earlier try on other sound
        stale.unlink()
    sf.write(str(W / "audio_16k.wav"), np.concatenate(sound), SR, subtype="PCM_16")
    save("segments.json", [dict(idx=i, start=round(a, 3), end=round(b, 3), file=f"seg_{i:03d}.wav")
                           for i, (a, b) in enumerate(chunks)])
    save("cut.json", dict(offset=round(spans[0][0], 3), start=round(lo, 3), end=round(hi, 3), audio=str(args.audio),
                          pieces=pieces))
    print(f"cut {asked:.2f} s of {Path(args.audio).name} in {len(spans)} piece(s), "
          f"{spans[0][0]:.2f}-{spans[-1][1]:.2f} s: {len(chunks)} chunk(s)")
    raise SystemExit(0)


# ---------------------------------------------------------------------------------------------- heard
if args.action == "heard":
    cut = load(W / "cut.json")
    found = [p for p in sorted(W.glob("words_*.json")) if not p.name.endswith("_stats.json")]
    words = load(found[0], []) if found else []
    pieces = cut.get("pieces") or [[0.0, cut["offset"]]]

    def by(t):
        """What to add to a moment of the cut sound to get that moment of the episode."""
        at, start = max((p for p in pieces if p[0] <= t + 0.001), key=lambda p: p[0], default=pieces[0])
        return start - at

    ws = [dict(word=w["word"].strip(), start=w["start"] + by(w["start"]), end=w["end"] + by(w["start"]))
          for w in sorted(words, key=lambda w: w["start"]) if w.get("word", "").strip()]
    mine = {x["id"] for x in part()}                         # a word of a line outside the part is that line's, not new
    stay = [x for x in lines if not x.get("hidden") and x["id"] not in mine]
    ws = [w for w in ws if cut["start"] - 0.05 <= (w["start"] + w["end"]) / 2 <= cut["end"] + 0.05
          and not any(x["start"] - 0.05 <= (w["start"] + w["end"]) / 2 <= x["end"] + 0.05 for x in stay)]
    for w in ws:
        w["end"] = plausible_end(w)
    old = part()

    def line_of(w):
        """The line that stands where the word is said (None: nobody was recognised there before)."""
        mid = (w["start"] + w["end"]) / 2
        return next((x["id"] for x in old if x["start"] - 0.05 <= mid <= x["end"] + 0.05), None)

    if args.lines:                                           # the lines named were asked about, not what is said
        ws = [w for w in ws if line_of(w)]                   # next to them

    # a line that stands there keeps its bounds and gets the words heard in it: who says what was decided with the
    # diarization and the frames, and a stretch heard alone knows neither (2026-12-26, a doorman's answer and the
    # heroine's next words, 0.1 s apart, came back as one line of his). Where no line stood the words are cut as
    # dub_episode_lines.py cuts them, at a pause and after a sentence.
    pieces, cur, at = [], [], None
    for w in ws:
        i = line_of(w)
        if cur:
            p = cur[-1]
            gap, dur, last = w["start"] - p["end"], p["end"] - cur[0]["start"], p["word"].rstrip()[-1:]
            pause = gap >= (1.2 if dur < 0.8 and last not in "," + END else 0.8) or (last in END and gap >= 0.2)
            if i != at or (i is None and pause):
                pieces.append((at, cur))
                cur = []
        cur.append(w)
        at = i
    if cur:
        pieces.append((at, cur))
    out = [dict(id=f"P{n:03d}", line=i, start=round(u[0]["start"], 3), end=round(u[-1]["end"], 3),
                words=[dict(word=w["word"], start=round(w["start"], 3), end=round(w["end"], 3)) for w in u])
           for n, (i, u) in enumerate(pieces)]
    save("phrases.json", dict(start=cut["start"], end=cut["end"], phrases=out))
    print(f"heard {len(ws)} words in {len(out)} pieces ({sum(1 for p in out if p['line'])} in lines that stand there): "
          + " | ".join(text_of(p["words"]) for p in out)[:400])
    raise SystemExit(0)


# ---------------------------------------------------------------------------------------------- lines
def long_cut(u, limit=20.0):
    """A line longer than limit seconds is cut at its longest pause (as dub_episode_lines.py)."""
    if u[-1]["end"] - u[0]["start"] <= limit or len(u) < 2:
        return [u]
    k = max(range(1, len(u)), key=lambda i: u[i]["start"] - u[i - 1]["end"])
    return long_cut(u[:k], limit) + long_cut(u[k:], limit)


if args.action == "lines":
    heard = load(W / "phrases.json")["phrases"]
    old = part()                                              # the lines that stand there now
    spoken = [x for x in lines if not x.get("hidden")]
    used = set(EDITS["added"]) | {r["id"] for r in (load(D / "tts" / LANG / "runs.json", {}).get("runs") or [])}
    delta, same, reworded, unheard = dict(lines={}, added={}), 0, 0, 0
    said = {}                                                 # line id -> the words heard in it now
    for p in heard:
        if p["line"]:
            said.setdefault(p["line"], []).extend(p["words"])
    for x in old:
        new = text_of(said[x["id"]]) if x["id"] in said else ""
        if not new:                                           # nothing is heard in it this time: it stays as it is
            unheard += 1                                      # (a quiet line is not thrown away by a second hearing)
        elif plain(new) == plain(x.get("text_src") or ""):
            same += 1                                         # the recognition rarely writes a line the same way twice:
        elif x.get("added"):                                  # punctuation and capitals alone are no change
            delta["added"][x["id"]] = dict(text_src=new)
            reworded += 1
        else:                                                 # back to the pipeline's own words: no edit at all
            own = new == (before[x["id"]].get("text_src") or before[x["id"]].get("text_uz"))
            delta["lines"][x["id"]] = dict(src=None if own else new)
            reworded += 1
    # words where no line stood: new lines, said by whoever speaks next to them (dub_who.py decides it properly)
    who = [OF[BY_ID[p["line"]]["speaker"]] if p["line"] in BY_ID else None for p in heard]
    for n, p in enumerate(heard):
        if who[n] is None:
            prev = who[n - 1] if n and p["start"] - heard[n - 1]["end"] < 0.6 else None
            nxt = who[n + 1] if n + 1 < len(heard) and heard[n + 1]["start"] - p["end"] < 0.6 else None
            close = min(spoken, key=lambda x: min(abs(x["start"] - p["end"]), abs(p["start"] - x["end"])), default=None)
            who[n] = prev or nxt or (OF[close["speaker"]] if close else next(iter(people), None))
    merged = []
    for k, p in zip(who, heard):                              # one voice's pieces are one line by the pipeline's rule
        if p["line"] or not k:
            merged.append(None)                               # a line that stands there: nothing joins across it
            continue
        u = p["words"]
        if merged and merged[-1] and merged[-1][0] == k:
            pu = merged[-1][1]
            gap, dur, last = u[0]["start"] - pu[-1]["end"], pu[-1]["end"] - pu[0]["start"], pu[-1]["word"].rstrip()[-1:]
            pause = 1.2 if dur < 0.8 and last not in "," + END else 0.8
            if not (gap >= pause or (last in END and dur >= 4.0 and gap >= 0.3) or (last in END and dur >= 15.0)):
                pu.extend(u)
                continue
        merged.append((k, list(u)))
    made = 0
    for k, u in ((k, v) for m in merged if m for k, u in [m] for v in long_cut(u)):
        a, b, text = u[0]["start"], u[-1]["end"], text_of(u)
        if b - a < 0.3:                                       # a short cry is a line; a scrap of a word is not
            if not (len(plain(text)) >= 2 and text[-1:] in "," + END):
                continue
            b = a + 0.3
        i = dub_edits.fresh_id("R", used)
        used.add(i)
        delta["added"][i] = dict(start=round(a, 2), end=round(b, 2), speaker=people[k]["id"], text="", text_src=text)
        made += 1
    delta["counts"] = dict(heard=made, reworded=reworded, same=same, unheard=unheard)
    save("delta.json", delta)
    print(f"{made} new line(s), {reworded} with other words, {same} heard as before, {unheard} not heard this time")
    raise SystemExit(0)


# ---------------------------------------------------------------------------------------------- target, texts
if args.action == "target":
    named = bool(args.lines)
    tg = [x for x in part(dub=True) if x["mode"] is None and (named or x.get("force") or not x.get("song"))]
    if args.step == "translate":
        tg = [x for x in tg if (x.get("text_src") or x.get("text_uz") or "").strip()]
    else:
        tg = [x for x in tg if tr.get(x["id"])]
    save("target.json", [x["id"] for x in tg])
    print(f"{len(tg)} line(s) to {args.step}")
    raise SystemExit(0)

got = load(args.new, {})
delta, failed = dict(lines={}, added={}), 0
for i in load(W / "target.json", []):
    text = ((got.get(i) or {}).get(LANG) or "").strip()
    if not text or i not in BY_ID:
        failed += 1
    elif BY_ID[i].get("added"):
        delta["added"][i] = dict(text=text)
    else:
        delta["lines"][i] = dict(text=None if text == base.get(i) else text)
delta["counts"] = dict(translated=len(delta["lines"]) + len(delta["added"]), untranslated=failed)
save("delta.json", delta)
print(delta["counts"])
