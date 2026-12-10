"""Shared helpers for the diarization benchmark (stdlib only, so every venv can import it).
An "item" is a folder holding audio_16k.wav (+ optional reference.rttm and words.json). Results for an item go to
<item>/diar_results/<kind>/<model>/ (for the STT clips, whose item folder is .../content, to .../diar_results/).
Runners take --items <dir> [<dir> ...] or the default list from diar_items()."""
import json
import re
import time
from collections import defaultdict
from pathlib import Path

BENCH = Path.home() / "stt_bench"
SIM = BENCH / "diar" / "sim"
SIM_DEV = BENCH / "diar" / "sim_dev"
REAL = [BENCH / "runs" / "taqdirlar_51min" / "content", BENCH / "content"]


def diar_items(which="all"):
    sim = sorted(p for p in SIM.glob("conv_*") if (p / "audio_16k.wav").exists())
    dev = sorted(p for p in SIM_DEV.glob("dev_*") if (p / "audio_16k.wav").exists())
    many = sorted(p for p in (BENCH / "diar" / "sim_many").glob("conv_*") if (p / "audio_16k.wav").exists())
    many_dev = sorted(p for p in (BENCH / "diar" / "sim_many_dev").glob("dev_*") if (p / "audio_16k.wav").exists())
    return {"sim": sim, "real": REAL, "all": sim + REAL, "dev": dev, "many": many, "many_dev": many_dev,
            "many_all": many + REAL}[which]


def results_dir(item):
    item = Path(item)
    return (item.parent if item.name == "content" else item) / "diar_results"


def audio_seconds(path):
    import wave
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


def gpu_peak_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except Exception:
        pass
    return None


def reset_gpu_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def normalize(turns):
    """(start, end, speaker) -> sorted, speakers renamed SPK_00.. by first appearance."""
    turns = sorted(((float(s), float(e), str(k)) for s, e, k in turns if float(e) > float(s)), key=lambda x: x[0])
    names, out = {}, []
    for s, e, k in turns:
        names.setdefault(k, f"SPK_{len(names):02d}")
        out.append((round(s, 3), round(e, 3), names[k]))
    return out


def write_rttm(path, turns, uri="audio"):
    with open(path, "w") as f:
        for s, e, k in turns:
            f.write(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n")


def read_rttm(path):
    turns = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            turns.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return turns


def fmt(t):
    m, s = divmod(max(0.0, t), 60)
    h, m = divmod(m, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}"


# ---------------------------------------------------------------- word -> speaker attribution
# v1 (until 2026-11-30): speaker at the word's midpoint, first matching turn wins. Two flaws showed up on the episode:
#  * ASR word ends often swallow the pause after the word (e.g. "charchadim" 263.4-265.6 s), so the midpoint lands in
#    the NEXT speaker's turn;
#  * with overlapping turns (padded handovers, overlap-aware systems) the word goes to whichever turn starts first,
#    i.e. the previous speaker.
# v2: score each word on its "core" (start + plausible length), pick the turn covering most of it, break ties by the
# turn the word sits deepest inside, then smooth one-/two-word speaker flips inside a pause-free phrase.
SENT_END = (".", "?", "!", "…")
# non-word sounds the ASR writes out (Ovoz especially): breath "h", humming "m", "mh", "mhm", "hmm", a stray "y".
# No Uzbek word consists only of h / m / y. Real interjections ("a", "e", "aa", "voy", "ey") are kept.
# English "my" does (2026-12-09: every English dub had lost it - "That is correct, my lord" -> "correct, lord").
FILLER = re.compile(r"^[hmy]+$")
NOT_FILLER = {"my"}


def is_filler(word):
    letters = re.sub(r"[^\w]", "", word.lower())
    return bool(letters) and bool(FILLER.match(letters)) and letters not in NOT_FILLER


def clean_words(words, drop_fillers=True):
    """ASR words ready for speaker attribution: punctuation-only tokens ("." "—") glued to the word before, non-word
    sounds (is_filler) dropped -- they only made one-letter lines like "SPK_04: Mh" or "SPK_02: M."."""
    out = []
    for w in words:
        if out and not any(c.isalnum() for c in w["word"]):
            out[-1] = dict(out[-1], word=out[-1]["word"] + w["word"], end=max(out[-1]["end"], w["end"]))
        else:
            out.append(dict(w))
    return [w for w in out if not (drop_fillers and is_filler(w["word"]))]


def word_core(w, per_letter=0.10, base=0.15, floor=0.30):
    """(core_start, core_end, stretched): the word clipped to a plausible spoken length; `stretched` = the ASR end
    reaches well past that length, i.e. a pause (or another voice) follows the word."""
    s, e = float(w["start"]), float(w["end"])
    letters = sum(ch.isalpha() for ch in w["word"])
    cap = max(floor, per_letter * letters + base)
    return s, min(e, s + cap), (e - s) > cap + 0.25


def _assign(cs, ce, turns, starts, near_max=1.0, cand_out=None):
    import bisect
    mid = (cs + ce) / 2
    i = bisect.bisect_right(starts, ce)
    pieces, depth = {}, {}
    for s, e, k in turns[max(0, i - 60):i]:          # turns are sorted by start; no turn is 60 turns long
        if min(ce, e) - max(cs, s) > 0:
            pieces.setdefault(k, []).append((max(cs, s), min(ce, e)))
            depth[k] = max(depth.get(k, -1e9), min(mid - s, e - mid))
    # coverage is per speaker (union of its turns inside the word): a word that a fragmented diarization cuts into
    # tiny turns (A 0.28 s + B 0.32 s + A 0.29 s) belongs to A, not to whoever owns the single longest piece
    per = {}
    for k, iv in pieces.items():
        tot, end = 0.0, -1e9
        for a, b in sorted(iv):
            if b > end:
                tot += b - max(a, end)
                end = b
        per[k] = tot
    if per:
        if cand_out is not None:                     # per-speaker coverage, best first
            cand_out.append(sorted(per.items(), key=lambda x: -x[1]))
        top = max(per.values())
        # near-ties go to the speaker whose turn holds the word deepest; the tolerance shrinks with the word, so a
        # 0.08 s word is not handed to a 0.01 s fragment
        tol = min(0.05, 0.25 * (ce - cs))
        return max((k for k in per if per[k] >= top - tol), key=lambda k: depth[k])
    if cand_out is not None:
        cand_out.append([])
    dist, near = 1e9, None
    for s, e, k in turns[max(0, i - 60):i + 5]:
        d = min(abs(mid - s), abs(mid - e))
        if d < dist:
            dist, near = d, k
    return near if near is not None and dist <= near_max else ((near or "SPK_??") + "?")


def phrases(words, gap=0.30):
    """Split word indices into pause-free phrases: break after sentence punctuation, a pause >= gap s, or a
    stretched word (its ASR end covers a pause)."""
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or w["word"].rstrip().endswith(SENT_END) or float(nxt["start"]) - float(w["end"]) >= gap \
                or word_core(w)[2]:
            out.append(cur)
            cur = []
    return out


def attribute_words(turns, words, method="v2", smooth=True, max_words=2, max_sec=0.8, decide=None, cand_out=None):
    """Speaker per word: list of dicts {word, start, end, speaker}. method "v1" = old midpoint/first-turn rule."""
    turns = sorted((float(s), float(e), k) for s, e, k in turns)
    starts = [t[0] for t in turns]
    out = []
    for w in words:
        if method == "v1":
            mid = (w["start"] + w["end"]) / 2
            spk, best, near = None, 1e9, "?"
            for s, e, k in turns:
                if s <= mid <= e:
                    spk = k
                    break
                d = min(abs(mid - s), abs(mid - e))
                if d < best:
                    best, near = d, k
            if spk is None:
                spk = near if best <= 1.0 else near + "?"
        else:
            cs, ce, _ = word_core(w)
            spk = _assign(cs, ce, turns, starts, cand_out=cand_out)
        out.append(dict(word=w["word"], start=w["start"], end=w["end"], speaker=spk))
    if method != "v1" and smooth:
        smooth_flips(out, max_words, max_sec, decide)
    return out


def smooth_flips(aw, max_words=2, max_sec=0.8, decide=None):
    """Inside a pause-free phrase a speaker change backed by only 1-2 short words is almost always a boundary error
    (a turn edge cutting through the phrase, or a spurious sub-second turn): give those words to the phrase's
    neighbouring speaker when it is the same on both sides, or the only side, and that side is longer.
    decide(word_indices, current, target) -> speaker label: lets a voice check overrule the merge (keep `current`, or
    give the words to another nearby speaker); words decided that way are not touched again."""
    frozen = set()
    for ph in phrases(aw):
        runs = []                                     # [speaker, [indices]]
        for i in ph:
            if runs and runs[-1][0] == aw[i]["speaker"]:
                runs[-1][1].append(i)
            else:
                runs.append([aw[i]["speaker"], [i]])
        if len(runs) < 2:
            continue
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for r, (spk, idx) in enumerate(runs):
                sec = sum(word_core(aw[i])[1] - word_core(aw[i])[0] for i in idx)
                if len(idx) > max_words or sec >= max_sec or idx[0] in frozen:
                    continue
                left = runs[r - 1] if r > 0 else None
                right = runs[r + 1] if r + 1 < len(runs) else None
                nb = [x for x in (left, right) if x is not None]
                if len(nb) == 2 and left[0] != right[0]:
                    continue                          # between two different speakers: ambiguous, keep
                if sum(len(x[1]) for x in nb) <= len(idx):
                    continue                          # neighbour no stronger than the flip itself
                tgt = nb[0][0]
                if decide is not None:
                    got = decide(idx, spk, tgt)
                    if got != tgt:
                        frozen.update(idx)
                        if got != spk:
                            for i in idx:
                                aw[i]["speaker"] = got
                            runs[r][0] = got
                        continue
                for i in idx:
                    aw[i]["speaker"] = tgt
                merged = []                           # re-run-length encode and start over
                for s_, ix in runs:
                    s_ = tgt if ix is idx else s_
                    if merged and merged[-1][0] == s_:
                        merged[-1][1].extend(ix)
                    else:
                        merged.append([s_, list(ix)])
                runs, changed = merged, True
                break
    return aw


def with_overlap(turns, d, max_gap=0.5):
    """Fixed overlap d at every handover A -> B (B starts within max_gap s after A ends): A end += d/2, B start -= d/2."""
    t = [list(x) for x in sorted(turns)]
    hand = []
    for i, (s, e, k) in enumerate(t):
        nxt = [(j, u) for j, u in enumerate(t) if u[2] != k and e - 0.05 <= u[0] <= e + max_gap]
        if nxt:
            hand.append((i, min(nxt, key=lambda x: x[1][0])[0]))
    for i, j in hand:
        t[i][1] += d / 2
        t[j][0] = max(0.0, t[j][0] - d / 2)
    return [(a, b, k) for a, b, k in t if b > a], len(hand)


def lines_from_words(aw, max_gap=2.0):
    lines = []
    for w in aw:
        if lines and lines[-1]["speaker"] == w["speaker"] and w["start"] - lines[-1]["end"] < max_gap:
            lines[-1]["text"] += " " + w["word"]
            lines[-1]["end"] = w["end"]
        else:
            lines.append(dict(speaker=w["speaker"], start=w["start"], end=w["end"], text=w["word"]))
    return lines


def format_lines(lines):
    return "\n".join(f"[{fmt(x['start'])}] {x['speaker']}: {x['text']}" for x in lines) + "\n"


def speaker_transcript(turns, words, method="v2"):
    """Speaker-attributed transcript (one line per speaker turn) from diarization turns + ASR word timestamps."""
    return format_lines(lines_from_words(attribute_words(turns, words, method=method)))


def write_results(item, kind, name, turns, metrics, extra_files=None):
    item = Path(item)
    d = results_dir(item) / kind / name
    d.mkdir(parents=True, exist_ok=True)
    turns = normalize(turns)
    write_rttm(d / "diarization.rttm", turns)
    (d / "segments.json").write_text(json.dumps([dict(start=s, end=e, speaker=k) for s, e, k in turns], indent=0))
    per = defaultdict(float)
    for s, e, k in turns:
        per[k] += e - s
    dur = audio_seconds(item / "audio_16k.wav")
    m = dict(metrics)
    m.update(item=str(item), audio_seconds=round(dur, 2), n_speakers=len(per), n_turns=len(turns),
             speech_seconds=round(sum(per.values()), 1),
             speaker_seconds={k: round(v, 1) for k, v in sorted(per.items(), key=lambda x: -x[1])})
    if m.get("processing_seconds"):
        m["rtf"] = round(m["processing_seconds"] / dur, 4)
        m["x_realtime"] = round(dur / m["processing_seconds"], 1)
    (d / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    if (item / "words.json").exists():
        aw = attribute_words(turns, json.loads((item / "words.json").read_text()))
        (d / "speaker_transcript.txt").write_text(format_lines(lines_from_words(aw)), encoding="utf-8")
        (d / "speaker_words.json").write_text(json.dumps(aw, ensure_ascii=False), encoding="utf-8")
    for fn, content in (extra_files or {}).items():
        (d / fn).write_text(content if isinstance(content, str) else json.dumps(content, indent=1), encoding="utf-8")
    print(f"[saved] {d}  speakers={len(per)} turns={len(turns)} x_rt={m.get('x_realtime')}", flush=True)
    return d


def item_args(ap):
    ap.add_argument("--items", nargs="*", default=None, help="item folders (default: all simulated + real clips)")
    ap.add_argument("--which", default="all", choices=["all", "sim", "real", "dev", "many", "many_dev", "many_all"])


def resolve_items(args):
    return [Path(p) for p in args.items] if args.items else diar_items(args.which)
