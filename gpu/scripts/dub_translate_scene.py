"""Dubbing translation with GLM, several lines per request ("scene mode"): the lines go in time order in groups of
--batch; each keeps its own scene context, speaker, emotion and syllable range, and the model returns all translations
in one JSON. Lines outside their range are sent back together in one follow-up request with their counts (at most 2
follow-ups per group; the closest version of each line is kept). One reasoning pass covers the whole group, so far fewer
requests and tokens than one request per line (dub_translate.py), with the same prompt rules.
Server rules are enforced by glm_client (<= 8 parallel, > 100 requests need --approved, backoff, timeout, lock).
Request time limit: GLM_TIMEOUT (default 300 s, the shared rule; the studio's key may answer at any length: 3600).
With --episode-script (speaker_words json of the whole episode) every request carries the full episode script as a
shared prefix (lines to translate are marked [Lxx] in it) instead of per-line context, so a batch can be any size; the
limit is output time (reasoning ~1k tokens per line at ~50 tok/s under the 300 s timeout). --batch 0 = all lines of a
language in one request. A request that runs out of tokens before answering is split in two and retried.
--batch auto: dynamic batches, as many lines as the model can answer within one request. The binding limit is not the
context (250k tokens; the 51-min script is ~18k) but output time: the server rule caps a request at 300 s and GLM writes
~40 tok/s per request, so max_tokens = tok/s x (300 s - margin). Lines are packed in time order while their predicted
reasoning+answer tokens (per line: a + b x target syllables, scaled by what earlier requests actually used) stay within
--fill of that; the first request runs alone to calibrate, the rest go up to --workers in parallel.
--count: how the model handles length - exact (count syllables, slowest), quick (count once), free (do not count at all,
write to ~N words; our code counts and sends misses back with exact counts), none (no numbers in the first request at
all, only the duration: "about as long as the Uzbek"; exact counts only for the lines that miss) - GLM counts syllables
whenever it sees a syllable number (even when told not to), and that counting is most of the reasoning tokens.
The studio's editor translates a part of a finished episode again: --only <ids> names the lines (the script still
shows the whole episode, only these are marked), --edits lays the person's changes over the lines first (dub_edits.py:
the original words as corrected, lines added or recognised again, who says them, where the dub sits); with its own
--tag the episode's translation stays as it is.
Usage: dub_translate_scene.py <set dir> [--batch 8|0|auto] [--langs ru,en] [--workers 4] [--tag glm_scene] [--url local]
       [--episode-script speaker_words_ovoz.json] [--count exact|quick|free] [--edits edits_ru.json --only L012,R003]
Writes translate_<tag>_log.json + translations_<tag>.json in dub_translate.py's format."""
import argparse
import json
import os
import re
import threading
import time
from pathlib import Path

import dub_edits
from dub_text import (ADDRESS, GENDER, LANG, ROLE_EN, SRC_LANG, as_question, ctx_lines, episode_script,  # noqa: E501
                      heard_gender, is_question, mmss,
                      src_text, target_range, units)
from glm_client import make_client

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("--model", default="GLM-5.3-Flash-NVFP4")
ap.add_argument("--batch", default="8", help="lines per request; 0 = all; auto = as many as fit (see above)")
ap.add_argument("--langs", default="ru,en")
ap.add_argument("--src", default="uz", choices=sorted(SRC_LANG), help="language of the episode")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--slots", type=int, default=0, help="requests this run can count on when others translate too (the "
                "batch size of a short video); 0 = --workers. It still uses up to --workers when slots are free")
ap.add_argument("--min-interval", type=float, default=2.0)
ap.add_argument("--approved", action="store_true")
ap.add_argument("--tag", default="glm_scene")
ap.add_argument("--url", default="")
ap.add_argument("--max-tokens", type=int, default=10000,
                help="per request; 0 = from the measured decode speed so a request ends within GLM_TIMEOUT "
                     "(always so with --batch auto)")
ap.add_argument("--roles", default="", help="JSON speaker label -> description (dub_line_cast.py); default: ROLE_EN")
ap.add_argument("--tok-s", type=float, default=40.0, help="auto: prior GLM decode speed per request, tokens/s")
ap.add_argument("--margin-s", type=float, default=30.0, help="auto: seconds kept free of the timeout (queue, prefill)")
ap.add_argument("--max-tokens-cap", type=int, default=32000,
                help="auto: never ask for more than this per request (no batch needs more; it is split instead)")
ap.add_argument("--fill", type=float, default=0.75, help="auto: pack predicted tokens up to this share of max_tokens")
ap.add_argument("--context", type=int, default=250000, help="model context window, tokens")
ap.add_argument("--extra", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--episode-script", default="", help="speaker_words json of the whole episode -> full script as context")
ap.add_argument("--dry-run", action="store_true", help="print the first request and exit")
ap.add_argument("--resume", action="store_true", help="keep the groups saved in translate_<tag>_partial.jsonl")
ap.add_argument("--quick-count", action="store_true", help="= --count quick")
ap.add_argument("--count", default="exact", choices=["exact", "quick", "free", "none"])
ap.add_argument("--fix-effort", default="same", choices=["same", "low"],
                help="length follow-ups: same = like the first request; low = without reasoning (the model gives "
                     "versions, our counter picks - fast, no syllable counting in reasoning)")
ap.add_argument("--notes-chars", type=int, default=120000,
                help="a batch that ran out of tokens while reasoning: last chars of its reasoning given to the answer")
ap.add_argument("--tokens-per-line", type=int, default=1800,
                help="reasoning + answer budget per line of a batch (stops reasoning loops early)")
ap.add_argument("--base-tokens", type=int, default=2000, help="budget per batch on top of --tokens-per-line")
ap.add_argument("--fallback-at", type=int, default=2,
                help="a batch of this many lines or fewer that does not fit the limit goes without reasoning at once")
ap.add_argument("--fix", default="counts", choices=["counts", "versions"],
                help="lines outside the range: counts = send the exact count and range back; versions = ask for 3 "
                     "versions about N%% shorter/longer (no syllable numbers) and pick the one in range")
ap.add_argument("--edits", default="", help="edits_<lang>.json of the studio's editor (dub_edits.py)")
ap.add_argument("--only", default="", help="translate these lines only (ids, comma-separated)")
args = ap.parse_args()
EDITS = dub_edits.load(args.edits) if args.edits else None
ONLY = {i for i in args.only.split(",") if i}
LABEL = ROLE_EN                                          # how a speaker is named in the script and the line list
CAST = ""
if args.roles:                                           # this episode's cast (dub_line_cast.py): full descriptions once
    ROLE_EN.clear()                                      # in a cast block, short "Name [gender]" labels everywhere else
    ROLE_EN.update(json.loads(Path(args.roles).read_text()))
    if EDITS:                                            # characters the editor added
        ROLE_EN.update(dub_edits.roles({}, EDITS))
    LABEL = {}
    voices = json.loads((Path(args.set_dir) / "manifest.json").read_text()).get("speakers", {})
    for k, desc in list(ROLE_EN.items()):
        g = GENDER.search(desc)
        # 2026-12-22: "Narrator, unnamed" of an Uzbek monologue (no grammatical gender) was a woman of 197 Hz and spoke
        # as a man in Russian: the pitch was measured, but the translator never saw it
        heard = heard_gender(desc, voices.get(k))
        if heard:
            ROLE_EN[k] = (f"{desc}; gender not named, by the voice probably a {heard} "
                          f"(median pitch {voices[k]['median_f0_hz']:.0f} Hz)")
        short = " ".join(re.split(r"[(:;/]", desc.split(",")[0])[0].split()[:4]) or k
        LABEL[k] = f"{short} [{g.group(1) if g else heard + ', by the voice' if heard else '?'}]"
    seen = {}
    for k, v in LABEL.items():                           # two labels with the same short name -> add the label
        seen.setdefault(v, []).append(k)
    for v, ks in seen.items():
        if len(ks) > 1:
            for k in ks:
                LABEL[k] = f"{v} {k}"
    CAST = "\n".join(f"- {LABEL[k]} (diarization label {k}): {ROLE_EN[k]}" for k in ROLE_EN)
if args.quick_count:
    args.count = "quick"
D = Path(args.set_dir)
m = json.loads((D / "manifest.json").read_text())
ROWS = m["lines"][: args.limit or None]
if EDITS:
    ROWS, _ = dub_edits.apply(ROWS, {}, EDITS, untranslated=True)
    for x in ROWS:
        x["dur"] = round(x["until"] - x["at"], 2)        # the slot the dub has on the timeline
        x.update({k: x.get(k) or v for k, v in (("emotion", "neutral"), ("context_before", ""), ("context_after", ""))})
LINES = sorted((x for x in ROWS if not x.get("hidden") and (not x.get("song") or x["id"] in ONLY)),
               key=lambda x: x["start"])                 # a song stays as it is, unless it is asked for by name

SRC = SRC_LANG[args.src]
SYSTEM = ("You are a professional dubbing adapter for a TV docu-drama. You turn " + SRC + " dialogue into natural spoken "
          "{lang} that a voice actor will say in the same time slot as the original. You get several lines at once; "
          "each comes with its own scene context, speaker, emotion and length range.\n"
          "Rules:\n- Keep the meaning, intent, emotion and register; keep names; keep polite vs familiar address "
          "(" + ADDRESS[args.src] + ") in the way {lang} speakers would express it.\n"
          "- Grammatical gender: what a speaker says about himself or herself (verbs, adjectives) agrees with the "
          "gender given for that speaker, in every line, even when the " + SRC + " words do not show it. When it is "
          "given 'by the voice', follow it unless the script clearly says otherwise.\n"
          "- Sound like real people talking, not like a written translation; adapt idioms.\n"
          "- The " + SRC + " text is speech-recognition output and may contain recognition errors: infer the intended "
          "words from context. Its punctuation is unreliable too: end a question with '?' and an exclamation with '!' "
          "whenever the meaning calls for it, even if the source line has no such mark (the voice actor reads the "
          "intonation from them).\n"
          "- Fit each line's slot: it must have the given number of {unit} (aim for the middle of the range); lengthen "
          "or shorten the wording naturally.\n"
          "- No stage directions, no quotes, no notes.\n"
          'Reply with JSON only: {{"lines": [{{"id": "...", "translation": "..."}}, ...]}} with every id exactly once.')


def unit_name(lang):
    return "characters" if lang == "zh" else "syllables"


def by_hand(x, indent=""):
    """A note for a line whose original words a person corrected in the studio's editor: they are not guesswork."""
    return (f"\n{indent}(a person corrected the words of this line: they are what is said, translate exactly them)"
            if x.get("src_edited") else "")


def line_block(x, lang):
    rng = target_range(lang, x["dur"])
    length = (f"must have {rng[0]}-{rng[1]} {unit_name(lang)} (aim ~{round(sum(rng) / 2)})" if rng else
              "must be speakable in about that time")
    return (f"### {x['id']} - speaker: {ROLE_EN.get(x['speaker'], x['speaker'])}; emotion heard: {x['emotion']}; "
            f"duration {x['dur']:.1f} s; {length}\n"
            f"Context before:\n{ctx_lines(x['context_before'][-400:])}\n"
            f"{SRC}: {src_text(x)}{by_hand(x)}\n"
            + (f"(Unclear audio: another speech recognizer heard \"{x['text_alt']}\". Translate the version that makes "
               f"sense in this scene.)\n" if x.get("text_alt") else "")
            + f"Context after:\n{ctx_lines(x['context_after'][:200])}")


SYLL_PER_WORD = {"ru": 1.9, "en": 1.15, "tr": 2.3, "kk": 2.3, "es": 2.0, "de": 1.7, "fr": 1.5}  # ru/en: our references
COUNT = {"exact": "",
         "quick": ("\n- Estimate syllable counts quickly (count vowel groups once); do not recount or polish at length "
                   "- lines that miss their range come back to you with the exact count."),
         "free": ("\n- Do NOT count syllables in your reasoning: length is checked automatically after you answer, and "
                  "any line that misses its range comes back to you with its exact count. Judge the length by ear "
                  "from the word count given; spend your thinking on meaning, tone and who speaks to whom."),
         "none": ""}
LEN_RULE = ("- Fit each line's slot: it must have the given number of {unit} (aim for the middle of the range); lengthen "
            "or shorten the wording naturally.\n")
LEN_RULE_NONE = ("- Fit each line's slot: it must take about as long to say as the original line (same duration, similar "
                 "length); do not count syllables - length is checked automatically after you answer, and a line that "
                 "misses comes back to you with its exact count and target.\n")
# predicted completion tokens per line = A + B x target syllables (reasoning + answer); fitted on the 12-line run
# (quick count: 248 + 19.5/syllable); free is a guess - the calibration request corrects both
COST = {"exact": (300, 28), "quick": (250, 20), "free": (120, 6), "none": (150, 10)}


def line_item(x, lang):
    rng = target_range(lang, x["dur"])
    if not rng or args.count == "none":
        length = "say it in about the same time as the original"
    elif args.count == "free" and lang in SYLL_PER_WORD:
        length = f"~{max(1, round(sum(rng) / 2 / SYLL_PER_WORD[lang]))} words ({rng[0]}-{rng[1]} {unit_name(lang)})"
    else:
        length = f"{rng[0]}-{rng[1]} {unit_name(lang)} (aim ~{round(sum(rng) / 2)})"
    return (f"- {x['id']} at {mmss(x['start'])} | {LABEL.get(x['speaker'], x['speaker'])} | emotion heard: "
            f"{x['emotion']} | {x['dur']:.1f} s | {length}\n  {SRC}: {src_text(x)}"
            + by_hand(x, "  ")
            + (f"\n  (unclear audio - another recognizer heard: {x['text_alt']}; translate the version that fits the scene)"
               if x.get("text_alt") else ""))


def first_message(xs, lang):
    if not SCRIPT:
        return (f"Translate these {len(xs)} lines into {LANG[lang]}.\n\n"
                + "\n\n".join(line_block(x, lang) for x in xs))
    cast = (f"Cast (from the whole script; speaker labels come from automatic diarization, notes say where a label "
            f"mixes people):\n{CAST}\n\n") if CAST else ""
    return (f"{cast}Full episode script ({SRC} speech recognition, timestamps and speakers; lines to translate are marked "
            f"[Lxx]):\n\n{SCRIPT}\n\n=== Translate these {len(xs)} marked lines into {LANG[lang]} "
            f"(use the script for who speaks to whom, names and what happens) ===\n"
            + "\n".join(line_item(x, lang) for x in xs))


def parse(msg):
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S)
    mm = re.search(r"\{.*\}", content, re.S)
    try:
        out = {}
        for d in json.loads(mm.group(0))["lines"]:
            vs = d.get("versions") or [d.get("translation") or ""]
            vs = [v.strip() for v in (vs if isinstance(vs, list) else [vs]) if isinstance(v, str) and v.strip()]
            if vs:
                out[d["id"]] = vs
        return out
    except Exception:
        return {}


def miss_of(text, lang, rng):
    u = units(text, lang)
    return u, (0 if not rng or u is None else (rng[0] - u if u < rng[0] else u - rng[1] if u > rng[1] else 0))


class Planner:
    """Hands out the next batch. Fixed mode: --batch lines. Auto: lines in time order while the predicted completion
    tokens stay within fill x max_tokens; predictions are rescaled from the requests that came back."""

    def __init__(self, langs):
        self.todo = {lang: [x for x in LINES if not ONLY or x["id"] in ONLY] for lang in langs}
        self.lock = threading.Lock()
        self.calibrated = threading.Event()
        self.rates, self.ratios = [], []
        self.tok_s, self.scale = args.tok_s, 1.0
        self.auto = args.batch == "auto"
        self.speed_cap = self.auto or not args.max_tokens          # max_tokens follows the measured speed
        self.fixed = (int(args.batch) or len(LINES)) if not self.auto else None
        self.start, self.light = self.fixed, 0
        if not self.auto:
            self.calibrated.set()

    def spread(self):
        """A short video (or the rest of a resumed one): smaller batches, so every parallel slot works - 60 lines with
        8 slots go 8 per request instead of 12 in 5 requests while 3 slots idle. Never below fallback_at + 1."""
        if self.auto or args.batch == "0":
            return
        total = sum(len(q) for q in self.todo.values())
        per = -(-total // max(1, args.slots or args.workers))
        self.fixed = self.start = max(min(self.fixed, args.fallback_at + 1), min(self.fixed, per))

    def max_tokens(self):
        if not self.speed_cap:
            return args.max_tokens
        timeout = float(os.environ.get("GLM_TIMEOUT", "300"))
        return min(args.max_tokens_cap, int(self.tok_s * (timeout - args.margin_s)))

    def unscaled(self, xs, lang):
        a, b = COST[args.count]
        return sum(a + b * (sum(target_range(lang, x["dur"]) or (10, 10)) / 2) for x in xs)

    def next(self):
        if STOP.exists():                                 # graceful stop: finish the requests in flight, start no more
            return None
        with self.lock:
            lang = next((l for l in self.todo if self.todo[l]), None)
            if lang is None:
                return None
            q = self.todo[lang]
            if self.auto:
                budget, n = args.fill * self.max_tokens(), 1
                while n < len(q) and self.scale * self.unscaled(q[:n + 1], lang) <= budget:
                    n += 1
                prompt = len(first_message(q[:n], lang)) / 2      # >= 2 chars per token for this text
                while n > 1 and prompt + self.max_tokens() > args.context:
                    n -= 1
                    prompt = len(first_message(q[:n], lang)) / 2
            else:
                n = self.fixed
            xs, self.todo[lang] = q[:n], q[n:]
            return xs, lang

    def observe(self, xs, lang, tokens, seconds, finish):
        with self.lock:
            if not self.auto:                    # fixed mode: shrink after a batch that did not fit, grow back by
                if finish == "length" and self.fixed > 3:             # one after 3 in a row that used < 60% of it
                    self.fixed = min(self.fixed, max(3, round(len(xs) * 0.75)))
                    print(f"  batch size -> {self.fixed}", flush=True)
                    self.light = 0
                elif finish == "stop" and len(xs) == self.fixed and self.fixed < self.start:
                    self.light = self.light + 1 if tokens and tokens < 0.6 * self.max_tokens() else 0
                    if self.light >= 3:                     # three light batches of the current size in a row
                        self.fixed, self.light = self.fixed + 1, 0
                        print(f"  batch size -> {self.fixed}", flush=True)
            if tokens and seconds and seconds > 5:
                self.rates.append(tokens / seconds)
                rs = sorted(self.rates)
                self.tok_s = min(args.tok_s * 1.25, rs[len(rs) // 5])      # a slow-ish request, not the mean
            if tokens:
                self.ratios.append(tokens / self.unscaled(xs, lang) * (1.3 if finish == "length" else 1.0))
                rs = sorted(self.ratios)
                self.scale = rs[-1] if len(rs) < 3 else rs[int(0.8 * (len(rs) - 1))]
        self.calibrated.set()


def model_s(t0):
    """Seconds since t0 without the time the request queued for a free slot of the key (shared with other runs):
    the planner's speed estimate must see the model's time only."""
    queued = client.queued_s() if hasattr(client, "queued_s") else 0.0
    return max(0.0, time.perf_counter() - t0 - queued)


NOTES = ("Your analysis notes from an earlier pass over these lines (the pass ran out of room before the answer):\n\n"
         "{notes}\n\nUse them - finish a line where they stop - and now give the answer in the required format for "
         "every line, without further analysis.")


def group(job, depth=0, low=False, notes=""):
    """low=True: no reasoning (reasoning_effort low) - for lines whose reasoning never ends within the request limit
    (e.g. garbled recognition the model keeps trying to decode). notes: that reasoning, so the answer without
    reasoning still builds on it."""
    xs, lang = job
    system = SYSTEM.format(lang=LANG[lang], unit=unit_name(lang)) + COUNT[args.count]
    if args.count == "none":
        assert LEN_RULE.format(unit=unit_name(lang)) in system
        system = system.replace(LEN_RULE.format(unit=unit_name(lang)), LEN_RULE_NONE)
    user = first_message(xs, lang)
    if notes:
        user += "\n\n" + NOTES.format(notes=notes[-args.notes_chars:])
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    best, calls = {}, []
    # Reasoning budget per line: a batch whose reasoning loops (seen on comedy: 12 lines -> 32 000 tokens, 9 min,
    # no answer) stops after ~1.8k tokens per line (normal 12-line batches: 4-16k) and then answers from its notes.
    mt = min(planner.max_tokens(), args.base_tokens + args.tokens_per_line * len(xs))
    # first answer + up to 2 length follow-ups; follow-ups without reasoning cost seconds, so one more round
    rounds = 4 if args.fix_effort == "low" else 3
    for attempt in range(rounds):
        t0 = time.perf_counter()
        try:
            no_think = low or (attempt > 0 and args.fix_effort == "low")
            extra = dict(reasoning_effort="low", max_tokens=3000) if no_think else dict(max_tokens=mt)
            r = client.chat(msgs, retry_timeout=not planner.speed_cap, **extra)
        except Exception as e:
            calls.append(dict(seconds=round(model_s(t0), 1), lines=len(xs) if attempt == 0 else None,
                              error=f"{type(e).__name__}: {e}"))
            if attempt == 0 and not low and ("timed out" in str(e) or isinstance(e, TimeoutError)):
                planner.observe(xs, lang, mt, 300, "length")
                return split(xs, lang, calls, depth)
            planner.calibrated.set()
            break
        msg = r["choices"][0]["message"]
        got = parse(msg)
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = r.get("usage", {})
        calls.append(dict(seconds=round(model_s(t0), 1), lines=len(xs) if attempt == 0 else None,
                          lang=lang, max_tokens=3000 if low else mt, no_reasoning=low or None,
                          predicted=round(planner.scale * planner.unscaled(xs, lang)) if attempt == 0 else None,
                          prompt_tokens=usage.get("prompt_tokens"), tokens=usage.get("completion_tokens"),
                          reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                          finish=r["choices"][0].get("finish_reason"), returned=len(got),
                          reasoning_chars=len(reasoning), reasoning=reasoning))
        if attempt == 0 and not low:
            planner.observe(xs, lang, calls[-1]["tokens"], calls[-1]["seconds"], calls[-1]["finish"])
            print(f"  {lang} {len(xs)} lines: {calls[-1]['tokens']} tok in {calls[-1]['seconds']} s "
                  f"({calls[-1]['finish']}, {len(got)} back); next scale {planner.scale:.2f}, "
                  f"{planner.tok_s:.0f} tok/s", flush=True)
        if attempt == 0 and not got and calls[-1]["finish"] == "length" and not low:
            # ran out of tokens while thinking: one request without reasoning answers from those notes (about a
            # minute) - instead of splitting and re-reasoning each half from scratch, one after another
            print(f"  {lang} {len(xs)} lines: reasoning hit the limit -> answer from its notes without reasoning",
                  flush=True)
            o, c = group((xs, lang), depth + 1, low=True, notes=reasoning)
            for r in o:
                r["from_notes"] = True
            return o, calls + c
        for x in xs:
            for text in got.get(x["id"], []):
                rng = target_range(lang, x["dur"])
                u, miss = miss_of(text, lang, rng)
                if x["id"] not in best or miss < best[x["id"]]["miss"]:
                    best[x["id"]] = dict(text=text, units=u, miss=miss, attempt=attempt)
        todo = [x for x in xs if x["id"] not in best or best[x["id"]]["miss"]]
        if not todo:
            break
        notes = []
        for x in todo:
            rng = target_range(lang, x["dur"])
            if x["id"] not in best:
                notes.append(f"- {x['id']}: missing - translate it")
            elif args.fix == "versions":                  # relative target, no syllable numbers -> no counting
                u, mid = best[x["id"]]["units"], sum(rng) / 2
                pct = max(10, round(abs(mid - u) / max(u, 1) * 20) * 5)
                notes.append(f"- {x['id']}: too {'short' if u < mid else 'long'} - make it about {pct}% "
                             f"{'longer' if u < mid else 'shorter'} (now: {best[x['id']]['text']})")
            else:
                notes.append(f"- {x['id']}: has {best[x['id']]['units']} {unit_name(lang)}, must have {rng[0]}-{rng[1]}")
        if args.fix == "versions":
            ask = ("\nFor each of these lines give 3 versions around that target, from shorter to longer, same meaning "
                   "and tone. Do not count syllables - the right one is picked automatically. Reply with JSON only: "
                   '{"lines": [{"id": "...", "versions": ["...", "...", "..."]}, ...]} for these ids only.')
        else:
            ask = "\nRephrase naturally (same meaning, same tone) to fit. Reply with JSON for these ids only."
        msgs += [{"role": "assistant", "content": msg.get("content") or ""},
                 {"role": "user", "content": "These lines need another version:\n" + "\n".join(notes) + ask}]
    sec = sum(c.get("seconds") or 0 for c in calls)
    tok = sum(c.get("tokens") or 0 for c in calls)
    out = []
    for x in xs:
        b = best.get(x["id"], dict(text="", units=None, miss=None, attempt=None))
        out.append(dict(id=x["id"], lang=lang, range=target_range(lang, x["dur"]), text=b["text"], units=b["units"],
                        fits=b["miss"] == 0, fixed_in=b["attempt"], group=[y["id"] for y in xs],
                        attempts=[dict(seconds=round(sec / len(xs), 2), tokens=round(tok / len(xs)))]))
    return out, calls


def split(xs, lang, calls, depth):
    if len(xs) <= args.fallback_at:                       # even a few lines do not fit: translate them without reasoning
        print(f"  {lang} {[x['id'] for x in xs]}: no answer within the limit -> without reasoning", flush=True)
        o, c = group((xs, lang), depth + 1, low=True)
        for r in o:
            r["no_reasoning"] = True
        return o, calls + c
    half = len(xs) // 2
    o1, c1 = group((xs[:half], lang), depth + 1)
    o2, c2 = group((xs[half:], lang), depth + 1)
    for o in o1 + o2:
        o["split_from"] = len(xs)
    return o1 + o2, calls + c1 + c2


def worker(k):
    if k:
        planner.calibrated.wait()                         # the first request alone sets the batch size
    while (job := planner.next()) is not None:
        out, cs = group(job)
        with done_lock:
            done.append((out, cs))
            with PARTIAL.open("a") as f:                  # survives a crash / ssh drop: --resume picks it up
                f.write(json.dumps(dict(results=out, calls=cs), ensure_ascii=False) + "\n")


SCRIPT = (episode_script(args.episode_script, [x for x in LINES if not ONLY or x["id"] in ONLY], LABEL)
          if args.episode_script else "")
langs = args.langs.split(",")
PARTIAL = D / f"translate_{args.tag}_partial.jsonl"
STOP = D / f"translate_{args.tag}.stop"                   # touch it to stop after the requests in flight
STOP.unlink(missing_ok=True)
done, done_lock = [], threading.Lock()
if args.resume and PARTIAL.exists():                      # groups finished by an earlier, interrupted run
    for row in PARTIAL.read_text().splitlines():
        rec = json.loads(row)
        if all(r["text"] for r in rec["results"]):
            done.append((rec["results"], rec["calls"]))
elif PARTIAL.exists() and not args.dry_run:
    PARTIAL.unlink()
have = {(r["id"], r["lang"]) for out, _ in done for r in out}
planner = Planner(langs)
for lang in langs:
    planner.todo[lang] = [x for x in planner.todo[lang] if (x["id"], lang) not in have]
planner.spread()
if have:
    print(f"resume: {len(have)} lines already translated", flush=True)
if args.dry_run:
    xs, lang = planner.next()
    msg = first_message(xs, lang)
    print(msg[:1500], "\n...\n", msg[-2500:])
    marked = set(re.findall(r"\[(L\d+)\]", SCRIPT))
    print(f"script chars {len(SCRIPT)}, marked {len(marked)}/{len(LINES)}, first request: {len(xs)} lines, "
          f"{len(msg)} chars, max_tokens {planner.max_tokens()}")
    raise SystemExit
est = sum(-(-planner.scale * planner.unscaled(planner.todo[lang], lang) // (args.fill * planner.max_tokens()))
          for lang in langs if planner.todo[lang]) if planner.auto else \
    sum(-(-len(planner.todo[lang]) // planner.fixed) for lang in langs)
client = make_client(args, int(est))
print(f"{sum(len(q) for q in planner.todo.values())} lines to do, batch {planner.fixed or args.batch} "
      f"(~{int(est)} first requests), count {args.count}, "
      f"max_tokens {planner.max_tokens()}, {args.workers} parallel, {args.model}", flush=True)
t0 = time.perf_counter()
_stop_live = threading.Event()


def live_progress():
    """Every 30 s: what the streamed requests are doing (shown as the step's log on the studio page)."""
    while not _stop_live.wait(30):
        line = client.live_summary() if hasattr(client, "live_summary") else None
        if line:
            print(f"  {line}", flush=True)


threading.Thread(target=live_progress, daemon=True).start()
threads = [threading.Thread(target=worker, args=(k,)) for k in range(args.workers)]
for t in threads:
    t.start()
for t in threads:
    t.join()
_stop_live.set()
wall = time.perf_counter() - t0
res = sorted((r for out, _ in done for r in out), key=lambda r: (langs.index(r["lang"]), r["id"]))
SRC_TEXT = {x["id"]: src_text(x) for x in LINES}
for r in res:                     # a question the ASR wrote without "?" still has to be voiced as a question
    if r["text"] and is_question(SRC_TEXT.get(r["id"], ""), args.src) and not r["text"].rstrip().endswith(("?", "?!")):
        r["text"], r["question_mark_added"] = as_question(r["text"]), True
calls = [c for _, cs in done for c in cs]
log = dict(model=args.model, mode=f"{'episode script' if SCRIPT else 'scene'}, batch {args.batch}, count {args.count}, "
                                  f"fix {args.fix}",
           extra=getattr(client, "extra", {}), script_chars=len(SCRIPT),
           failed=sum(not r["text"] for r in res), wall_s=round(wall, 1), n=len(res), http_requests=client.requests,
           calls=len(calls), first_requests=sum(1 for c in calls if c.get("lines")),
           tokens=sum(c.get("tokens") or 0 for c in calls), workers=args.workers,
           fits=sum(r["fits"] for r in res), fit_first=sum(r["fits"] and r["fixed_in"] == 0 for r in res),
           with_range=sum(r["range"] is not None for r in res), final_scale=round(planner.scale, 2),
           final_tok_s=round(planner.tok_s, 1), call_log=calls, results=res)
(D / f"translate_{args.tag}_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
tr = {}
for r in res:
    tr.setdefault(r["id"], {})[r["lang"]] = r["text"]
(D / f"translations_{args.tag}.json").write_text(json.dumps(tr, ensure_ascii=False, indent=1))
print({k: v for k, v in log.items() if k not in ("results", "call_log")})
for c in calls:
    print("  call", {k: v for k, v in c.items() if k != "reasoning"})
