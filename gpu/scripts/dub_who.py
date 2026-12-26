"""Who says the lines of a part of a finished episode, decided again from the script: the step "who" of the studio's
editor (backend/apps/dubbing/editing.py, a `redo` request), for a stretch of the timeline or the lines named.

It is asked the way the cast step asks it (dub_line_cast.py), of the LLM that reads the script: the cast, the script
around the part with the speaker every line has now, and the lines in doubt; VOTES answers, and a line changes hands
only when most of them name the same other character.

The wording was tried on that episode (2026-12-26, two scenes of 16 lines and one of 12, the cast right in all of
them): nothing moved; of three lines given to the wrong woman on purpose, the one that names her came back and a
question and its answer swapped between the two did not - it is careful, not thorough. Told that the speakers shown
are only a guess it did no better; shown no speaker at all, it reasoned until the tokens ran out, every time.
Without the long reasoning (--effort low: 15 s a scene instead of 2-5 minutes) it was as good on those scenes and
swapped four lines of a phone call that every careful run had left alone: the worker asks with the reasoning.

Not by the voice. The first version gave a line to the character whose voiceprint (CAM++ on the voice stem) it was
nearest to. 2026-12-26, "Rangsiz gullar" 1 (641 lines): in the workshop scene the lines of two women and a man were
0.6-0.85 alike whoever said them, and all nearer to "the boss's voice" (her 17 other lines are in that room too) than
to their own characters' - 7 lines the cast had right would have gone to the wrong woman with 0.8-0.9. A voiceprint
of a line carries the room as much as the speaker; dub_line_cast.py found the same (the voice alone names the right one
of four main characters in 96 phrases of 163).

Usage: dub_who.py <set> <lang> <work dir> (--lines a,b | --start S --end E) [--edits edits_<lang>.json]
       [--translations translate_glm_<lang>_log.json] [--src uz] [--votes 3] [--dry-run]     (env: envs/dub)
-> <work>/delta.json {"lines": {id: {"speaker": label | null}}, "added": {id: {"speaker": label}}, "counts": {...}}
   (as dub_redo.py writes it), <work>/who_log.json (the requests and their tokens)"""
import argparse
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import dub_edits
from dub_text import SRC_LANG, mmss

VOTES = 3            # answers per block; a line changes hands when most of them agree on another character
BLOCK = 60           # lines in doubt per request
AROUND_S = 150       # s of the script before and after the part given with it
AROUND_N = 120       # ... and at most so many lines on each side
WORKERS = 8          # the key's limit (glm_client keeps it across all runs)
MODEL = "GLM-5.3-Flash-NVFP4"

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("work")
ap.add_argument("--edits", default="")
ap.add_argument("--translations", default="")
ap.add_argument("--start", type=float, default=None)
ap.add_argument("--end", type=float, default=None)
ap.add_argument("--lines", default="")
ap.add_argument("--src", default="uz")
ap.add_argument("--votes", type=int, default=VOTES)
ap.add_argument("--url", default="", help="a local OpenAI-compatible server instead of GLM")
ap.add_argument("--dry-run", action="store_true", help="print the first request and exit")
ap.add_argument("--effort", default="full", choices=("full", "low"), help="low: the answer without the model's long reasoning")
args = ap.parse_args()
D, W = Path(args.set_dir), Path(args.work)
W.mkdir(parents=True, exist_ok=True)
SRC = SRC_LANG.get(args.src, args.src)

m = json.loads((D / "manifest.json").read_text())
EDITS = dub_edits.load(args.edits)
lines, _ = dub_edits.apply(sorted(m["lines"], key=lambda x: x["start"]), {}, EDITS, untranslated=True)
lines = [x for x in lines if not x.get("hidden")]
before = {x["id"]: x for x in m["lines"]}
cast_file = D / "roles.json"
ROLES = dub_edits.roles(json.loads(cast_file.read_text()) if cast_file.exists() else {}, EDITS)
people, OF = dub_edits.cast(lines, ROLES)
NAMES = {p["name"].lower(): k for k, p in people.items()} | {p["id"]: k for k, p in people.items()} | OF


def said(x):
    return (x.get("text_src") or x.get("text_uz") or "").strip()


if args.lines:
    ids = set(args.lines.split(","))
    part = [x for x in lines if x["id"] in ids]
else:
    part = dub_edits.inside(lines, args.start, args.end)
part = [x for x in part if said(x) and not x.get("song")]     # a song has no speaker to find; no words, nothing to go by

SYSTEM = (
    f"You are the script supervisor of a dubbing studio. An episode in {SRC} was recognised automatically and every "
    "line of its script was given to a character of the cast. For the lines marked [?] the speaker is in doubt: "
    "decide who says each of them.\n"
    "Go by what is said: who is addressed and by what name, who answers whom, what each character wants in the scene, "
    "what he or she knows, grammatical gender, polite or familiar address. The lines around help, though a speaker "
    "there may be wrong too, and the recognition makes mistakes in the words.\n"
    "A marked line shows the speaker it has now. Keep it unless the script speaks against it: a change needs a "
    "reason you can name.\n"
    'Reply with JSON only: {"lines": [{"id": "L012", "speaker": "CHR_03"}, ...]} with every marked line exactly '
    'once and the speaker by the id of the cast. When nobody of the cast can be saying a line, answer "OTHER".'
)


def cast_text():
    out = []
    for p in sorted(people.values(), key=lambda p: p["id"]):
        role = ROLES.get(p["id"]) or ROLES.get(p["id"].rstrip("?")) or p["name"]
        out.append(f"- {p['id']}: {role}")
    return "\n".join(out)


def request(block):
    """The messages for one block of lines in doubt, with the script around it."""
    doubt = {x["id"] for x in block}
    a, b = block[0]["start"] - AROUND_S, block[-1]["end"] + AROUND_S
    first = next(n for n, x in enumerate(lines) if x["id"] == block[0]["id"])
    last = next(n for n, x in enumerate(lines) if x["id"] == block[-1]["id"])
    shown = [x for n, x in enumerate(lines) if a <= x["start"] <= b and first - AROUND_N <= n <= last + AROUND_N]
    rows = []
    for x in shown:
        who = people[OF[x["speaker"]]]
        mark = f"[?{x['id']}] " if x["id"] in doubt else ""
        rows.append(f"{mmss(x['start'])} {mark}{who['id']} {who['name']}: {said(x)}")
    user = (f"Cast:\n{cast_text()}\n\nScript from {mmss(shown[0]['start'])} to {mmss(shown[-1]['end'])} "
            f"(time, the speaker it has now, the words):\n" + "\n".join(rows)
            + f"\n\nDecide the speaker of these {len(block)} lines: " + ", ".join(x["id"] for x in block))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def answer(msg, block):
    """{line id: character key} from a reply; a line with no usable answer is not in it."""
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S)
    found = re.search(r"\{.*\}", content, re.S)
    try:
        rows = json.loads(found.group(0))["lines"]
    except Exception:
        return {}
    ids, out = {x["id"] for x in block}, {}
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or r.get("id") not in ids:
            continue
        name = str(r.get("speaker") or "").strip()
        k = NAMES.get(name) or NAMES.get(name.lower()) or NAMES.get(name.split()[0] if name else "")
        if k:
            out[r["id"]] = k
    return out


blocks = [part[n:n + BLOCK] for n in range(0, len(part), BLOCK)]
if args.dry_run:
    if blocks:
        for msg in request(blocks[0]):
            print(f"--- {msg['role']}\n{msg['content']}")
    print(f"{len(part)} line(s) in doubt, {len(blocks)} block(s) x {args.votes} answers")
    raise SystemExit(0)
delta = dict(lines={}, added={})
calls, lock = [], threading.Lock()
if part:
    from glm_client import make_client

    jobs = [(b, v) for b in blocks for v in range(args.votes)]
    client = make_client(SimpleNamespace(model=MODEL, workers=min(WORKERS, len(jobs)), approved=False, min_interval=2.0,
                                         extra="", max_tokens=12000, url=args.url), len(jobs))

    def ask(job):
        block, _ = job
        try:
            limit = (dict(reasoning_effort="low", max_tokens=2000 + 60 * len(block)) if args.effort == "low"
                     else dict(max_tokens=min(24000, 4000 + 600 * len(block))))
            r = client.chat(request(block), **limit) or {}
            got = answer(r["choices"][0]["message"], block)
        except Exception as e:                                # an answer less: the others still vote
            with lock:
                calls.append(dict(lines=len(block), error=f"{type(e).__name__}: {e}"))
            return {}
        usage = r.get("usage", {})
        with lock:
            calls.append(dict(lines=len(block), returned=len(got), prompt_tokens=usage.get("prompt_tokens"),
                              tokens=usage.get("completion_tokens"),
                              reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")))
        return got

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
        answers = list(pool.map(ask, jobs))
    votes = {}
    for got in answers:
        for i, k in got.items():
            votes.setdefault(i, []).append(k)
    for x in part:
        mine, got = OF[x["speaker"]], Counter(votes.get(x["id"], []))
        if not got:
            continue
        k, n = got.most_common(1)[0]
        if k == mine or 2 * n <= args.votes:                  # most of the answers asked for, not of those that came
            continue
        print(f"  {x['id']} {mmss(x['start'])}: {people[mine]['name']} -> {people[k]['name']} ({n} of {args.votes}) "
              f"| {said(x)[:60]}")
        if x.get("added"):
            delta["added"][x["id"]] = dict(speaker=people[k]["id"])
        else:                                                 # back to the pipeline's own label: no edit at all
            own = OF.get(before[x["id"]]["speaker"]) == k
            delta["lines"][x["id"]] = dict(speaker=None if own else people[k]["id"])
    if not any("error" not in c for c in calls):
        raise SystemExit("the LLM gave no answer: " + "; ".join(c.get("error", "") for c in calls)[:500])
moved = len(delta["lines"]) + len(delta["added"])
delta["counts"] = dict(checked=len(part), moved=moved)
(W / "delta.json").write_text(json.dumps(delta, ensure_ascii=False))
(W / "who_log.json").write_text(json.dumps(dict(model=MODEL, call_log=calls), ensure_ascii=False))
print(f"{moved} of {len(part)} line(s) given to another character")
