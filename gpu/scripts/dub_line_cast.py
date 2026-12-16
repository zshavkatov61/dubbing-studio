"""Who says every line, decided from the script - before the lines are built (one voice per CHARACTER in the dub).

The diarization groups voices by sound only. In a show with many characters, shouting and effects that is not enough:
2026-12-16, "They Called Him Powerless" (25 min, en): 11 voice groups, nearly every one a mix of characters - Chairman
Vance (28 phrases) had no group of his own and spoke with Owen's voice everywhere, and phrases of two or three people
were one line. Checked by hand on the 222 phrases of the four main characters: 156 had the right voice. Naming the
groups (the older dub_roles.py) and moving single lines (dub_line_moves.py) cannot repair that.
Here the words are cut into phrases (voice group change, sentence end, pause) and GLM names the speaker of each:
  1. one request: the cast (one entry per person, whatever he is called) and the story in a few sentences;
  2. blocks of ~BLOCK phrases in parallel, each with the whole script, the cast and the story. The voice group and the
     pitch of a phrase are hints. Short blocks keep the reasoning short: one request for everything ran out of tokens
     (10 minutes of reasoning, no answer - three times out of four that day).
  3. every block is answered VOTES times and the majority names the speaker; where the answers differ, the phrase's own
     voice (CAM++ fingerprint) chooses among the characters they named. On those 222 phrases: one answer 191-205 right,
     majority 203, with the voice 207; the whole step run anew 203. (The voice alone found the right one of the four
     in 96 of 163.)
Bit parts missing from the cast go to "another man / woman", one voice per voice group.
Every finished request is saved (line_cast_partial.json): a step stopped because the LLM server went away continues
with the missing blocks. A phrase without an answer keeps its voice group's most frequent character.
The words get the character's label (CHR_01 = the one who speaks most; the diarization's stays in speaker_diar), so
everything after - lines, script, translation, voicing - works with characters.
Usage: dub_line_cast.py <set dir> <speaker words json> --lang en [--title T] [--voiceprint-python envs/nemotron python]
       (env: envs/dub; needs stems/)
-> the words file relabelled, <set>/roles.json {label: "Name, role, a man"}, <set>/line_cast.json, roles_log.json"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dub_text import SRC_LANG

BLOCK = 70           # phrases per request
VOTES = 3            # answers per block; the majority names the speaker (one answer alone: 86-92 % right, see above)
VOTE_COS = 0.1       # one answer's weight against the voice's cosine
WORKERS = 8          # the key's limit (glm_client keeps it across all runs)
PAUSE = 0.8          # s: a longer pause starts a new phrase
ENDS = ".?!。？！؟…"
GEN = {"man": "a man", "woman": "a woman", "boy": "a boy", "girl": "a girl"}
MODEL = "GLM-5.3-Flash-NVFP4"
OTHER = [dict(id="XM", name="Another man", role="a bit part not in this cast, or a man in the crowd", gender="man"),
         dict(id="XW", name="Another woman", role="a bit part not in this cast, or a woman in the crowd",
              gender="woman")]

RULES = (
    "Phrases come from speech recognition: number [time] voice-group pitch: words. The voice group is an automatic "
    "guess by sound and only a weak hint: one group often mixes several characters, and one character is often split "
    "over several groups. The pitch is of that phrase; shouting raises it.\n"
    "Decide from the story: who is addressed and who answers, names and forms of address, what each character knows "
    "and wants. A sentence cut into pieces has one speaker. The speaker can change inside a voice group.")


def phrases(words):
    """Words (time order) -> phrases of one voice group: cut at a group change, a sentence end, a pause."""
    out, cur = [], []
    for w in words:
        if cur and (w["speaker"] != cur[-1]["speaker"] or w["start"] - cur[-1]["end"] >= PAUSE
                    or cur[-1]["word"].rstrip()[-1:] in ENDS):
            out.append(cur)
            cur = []
        cur.append(w)
    return out + ([cur] if cur else [])


def blocks(ph, size=BLOCK):
    """[(first, last)] phrase numbers (from 1): about `size` each, cut at the longest pause near the border."""
    n = len(ph)
    k = max(1, round(n / size))
    cuts = [0]
    for i in range(1, k):
        at, reach = round(i * n / k), max(1, size // 5)
        near = range(max(cuts[-1] + 1, at - reach), min(n - 1, at + reach) + 1)
        cuts.append(max(near, key=lambda j: ph[j][0]["start"] - ph[j - 1][-1]["end"]))
    cuts.append(n)
    return [(a + 1, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def expand(text, ids, a, b):
    """"1-3A 4B 5-6A" -> {1: "A", ...}: numbers inside a..b and known characters only."""
    out = {}
    for x, y, c in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?\s*[:=]?\s*([A-Z]+)(?![a-z])", text):
        if c in ids:
            for i in range(int(x), int(y or x) + 1):
                if a <= i <= b:
                    out[i] = c
    return out


def found_json(msg):
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S)
    mm = re.search(r"\{.*\}", content, re.S)
    try:
        return json.loads(mm.group(0)) if mm else None
    except ValueError:
        return None


def clean_cast(chars):
    """The model's character list -> [{"id", "name", "role", "gender"}] with usable, unique ids."""
    out, seen = [], set()
    for c in chars if isinstance(chars, list) else []:
        i = str((c or {}).get("id") or "").strip().upper()
        if re.fullmatch(r"[A-Z]+", i) and i not in seen | {"XM", "XW"}:
            seen.add(i)
            out.append(dict(id=i, name=str(c.get("name") or "").strip(), role=str(c.get("role") or "").strip(),
                            gender=str(c.get("gender") or "unknown").strip().lower()))
    return out


def majority(answers):
    """[{number: id}] -> ({number: the id most answers gave (a tie: the earliest answer's)}, {number: [ids]})"""
    votes = defaultdict(list)
    for a in answers:
        for i, c in a.items():
            votes[int(i)].append(c)
    return {i: max(cs, key=lambda c: (cs.count(c), -cs.index(c))) for i, cs in votes.items()}, dict(votes)


def by_voice(who, votes, prints):
    """Phrases the answers differ on: among the characters they named, the one whose voice is closest (the mean
    fingerprint of the phrases every answer gave him); each answer counts VOTE_COS. -> {number: id} of the changes"""
    import numpy as np

    sums = {}
    for i, v in prints.items():
        if len(set(votes.get(i, []))) == 1:
            sums[who[i]] = sums.get(who[i], 0) + np.array(v)
    mean = {c: v / (np.linalg.norm(v) or 1.0) for c, v in sums.items()}
    out = {}
    for i, cs in votes.items():
        if len(set(cs)) > 1 and i in prints:
            v = np.array(prints[i])
            best = max(dict.fromkeys(cs), key=lambda c: (float(v @ mean[c]) if c in mean else 0.0)
                       + VOTE_COS * cs.count(c))
            if best != who[i]:
                out[i] = best
    return out


def fill(who, ph):
    """A phrase the model left out: its voice group's most frequent character, else the nearest phrase's."""
    by = defaultdict(Counter)
    for i, c in who.items():
        by[ph[i - 1][0]["speaker"]][c] += 1
    missing = [i for i in range(1, len(ph) + 1) if i not in who]
    full = dict(who)
    for i in missing:
        g = by.get(ph[i - 1][0]["speaker"])
        full[i] = g.most_common(1)[0][0] if g else who[min(who, key=lambda j: abs(j - i))]
    return full, missing


def split_others(who, ph, cast):
    """"Another man / woman" is not one person: one entry per voice group (XM@SPK_07). -> (who, cast)"""
    other = {c["id"]: c for c in OTHER}
    who = {i: f"{c}@{ph[i - 1][0]['speaker'].rstrip('?')}" if c in other else c for i, c in who.items()}
    extra = [dict(other[k.split("@")[0]], id=k) for k in sorted({c for c in who.values() if "@" in c})]
    return who, [c for c in cast if c["id"] not in other] + extra


def labels_of(who, ph):
    """Character id -> label: CHR_01 speaks most."""
    t = Counter()
    for i, c in who.items():
        t[c] += ph[i - 1][-1]["end"] - ph[i - 1][0]["start"]
    return {c: f"CHR_{n:02d}" for n, (c, _) in enumerate(t.most_common(), 1)}


def describe(cast, labels):
    """roles.json: "Name, role, a man" per label. The voicing pools references by the name (the text before the first
    comma), so a name has no comma and no two characters share one."""
    roles, used = {}, Counter()
    for c in cast:
        if c["id"] not in labels:
            continue
        name = re.sub(r"\s*,\s*", " ", c["name"]) or c["role"].split(",")[0] or labels[c["id"]]
        used[name.lower()] += 1
        if used[name.lower()] > 1:
            name = f"{name} {used[name.lower()]}"
        roles[labels[c["id"]]] = ", ".join(p for p in (name, c["role"], GEN.get(c["gender"])) if p)
    return roles


def pitches(ph, stem):
    """Median pitch of each phrase on the voice stem, Hz (None: too little voice)."""
    import librosa
    import numpy as np
    import soundfile as sf

    voc, sr = sf.read(str(stem), dtype="float32")
    voc = voc.mean(1) if voc.ndim > 1 else voc

    def one(u):
        y = voc[int(u[0]["start"] * sr):int(min(u[-1]["end"], u[0]["start"] + 4.0) * sr)]
        if len(y) < 2048:
            return None
        f, v, _ = librosa.pyin(y, fmin=60, fmax=500, sr=sr, frame_length=1024)
        f = f[v & ~np.isnan(f)]
        return round(float(np.median(f))) if len(f) >= 8 else None

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, ph))


def fingerprints(ph, D, python):
    """{number: CAM++ fingerprint} of the phrases of 0.5 s and more (dub_voiceprints.py in its own environment);
    {} when it cannot be made - the majority then stands."""
    a, b = D / "line_cast_spans.json", D / "line_cast_prints.json"
    a.write_text(json.dumps({str(i): [u[0]["start"], u[-1]["end"]] for i, u in enumerate(ph, 1)}))
    try:
        subprocess.run([python, str(Path(__file__).parent / "dub_voiceprints.py"), str(D), "--spans", str(a), str(b)],
                       check=True, timeout=900)
        return {int(k): v for k, v in json.loads(b.read_text()).items()}
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        print(f"no voice fingerprints ({type(e).__name__}: {str(e)[:200]}): the majority decides", flush=True)
        return {}
    finally:
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)


def main():
    from glm_client import GLM

    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("words")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--title", default="")
    ap.add_argument("--voiceprint-python", default="", help="Python of envs/nemotron: the voice decides split votes")
    args = ap.parse_args()
    D, wpath = Path(args.set_dir), Path(args.words)
    words = sorted((w for w in json.loads(wpath.read_text())), key=lambda w: w["start"])
    for w in words:  # a run stopped between its two writes: start from the diarization's labels again
        w["speaker"] = w.pop("speaker_diar", w["speaker"])
    ph = phrases([w for w in words if w.get("word", "").strip()])
    if not ph:
        raise SystemExit("no words to cast")
    part = D / "line_cast_partial.json"
    saved = json.loads(part.read_text()) if part.exists() else {}
    if saved.get("n") != len(ph):
        saved = {"n": len(ph), "pitch": pitches(ph, D / "stems/vocals_16k.wav"), "tries": [], "cast": None,
                 "blocks": {}}
    lock = threading.Lock()

    def save():
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved, ensure_ascii=False))
        tmp.replace(part)

    save()
    join = "" if args.lang == "zh" else " "
    script = "\n".join(
        f"{i} [{int(u[0]['start'] // 60)}:{u[0]['start'] % 60:04.1f}] {u[0]['speaker'].replace('SPK_', 'g')} "
        f"{f'{p}Hz' if p else '-'}: {join.join(w['word'].strip() for w in u)}"
        for i, (u, p) in enumerate(zip(ph, saved["pitch"]), 1))
    head = (f"Programme ({SRC_LANG.get(args.lang, args.lang)}): {args.title or '-'}\n\nThe whole script, {len(ph)} "
            f"phrases:\n{script}\n\n")
    glm = GLM(MODEL, workers=WORKERS, n_jobs=1 + VOTES * (len(ph) // BLOCK + 1), approved=True)
    stop = threading.Event()

    def live():
        while not stop.wait(30):
            line = glm.live_summary()
            if line:
                print(f"  {line}", flush=True)

    threading.Thread(target=live, daemon=True).start()

    def ask(system, user, good, what, max_tokens):
        """One answer that `good` accepts. Out of tokens while reasoning: once more with those notes."""
        notes = ""
        for _ in range(3):
            t0 = time.perf_counter()
            body = user + (f"\n\nYour notes from an earlier pass (they stop before the answer):\n{notes}\n\nNow give "
                           "the JSON, without further analysis." if notes else "")
            r = glm.chat([{"role": "system", "content": system}, {"role": "user", "content": body}],
                         max_tokens=max_tokens, reasoning_effort="low")
            c = r["choices"][0]
            msg = c["message"]
            res = good(found_json(msg))
            with lock:
                saved["tries"].append(dict(purpose=what, seconds=round(time.perf_counter() - t0 - glm.queued_s(), 1),
                                           usage=r.get("usage"), finish=c.get("finish_reason"),
                                           content=msg.get("content"), ok=res is not None))
                save()
            print(f"  {what}: {saved['tries'][-1]['seconds']} s, {(r.get('usage') or {}).get('completion_tokens')} "
                  f"tokens, {'ok' if res is not None else 'no answer'} ({c.get('finish_reason')})", flush=True)
            if res is not None:
                return res
            notes = (msg.get("reasoning_content") or "")[-30000:]
        return None

    if not saved["cast"]:
        system = ("You prepare the cast of a TV programme for dubbing: every character gets one voice of his own.\n"
                  + RULES + "\nList every person who speaks. A person called by different names (a name, a title, "
                  "'father', 'the captain') is ONE entry; say all the names in the role. Different people are never "
                  "one entry: an announcer, a doctor, a nurse, a thug, a fan are each their own, and people in a crowd "
                  "are 'Man in the crowd' and 'Woman in the crowd', never a named character or his follower. Then "
                  "tell the story in "
                  "5-10 sentences with the names: who wants what, who is related to whom, secrets and wrong beliefs, "
                  "and in which time ranges the scenes play. Keep the reasoning short. Reply with JSON only: "
                  '{"characters": [{"id": "A", "name": "...", "role": "short role and relation to the others, in '
                  'English", "gender": "man|woman|boy|girl|unknown"}], "story": "..."}; ids are capital letters.')

        def good(d):
            c = clean_cast((d or {}).get("characters"))
            return {"characters": c, "story": str(d.get("story") or "")} if c else None

        saved["cast"] = ask(system, head + "Give the cast and the story.", good, "cast", 8000)
        if not saved["cast"]:
            raise SystemExit("no cast list from GLM")
        save()
    cast = saved["cast"]["characters"] + OTHER
    ids = {c["id"] for c in cast}
    people = "\n".join(f"{c['id']} = {c['name']}: {c['role']} ({c['gender']})" for c in cast)
    system = ("You work out who says every phrase of a TV programme for dubbing: a phrase given to the wrong character "
              "is heard in the wrong voice.\n" + RULES + "\nShouts about a character from the crowd, an announcement "
              "or a staff answer are not the main characters' phrases. A man's phrase never goes to a woman or the "
              "other way round (a low pitch is a man's; a high one can be a shouting man's too). Keep the reasoning "
              "short: one pass over the phrases, no re-checking. Reply with JSON only: "
              '{"phrases": "12-14A 15B 16-17A"} - number or range, then the character\'s id; every number asked for '
              "exactly once, in order.")

    def block(job):
        (a, b), vote = job
        key = f"{a}-{b}/{vote}"
        if key in saved["blocks"]:
            return

        def good(d):
            got = expand(str((d or {}).get("phrases") or ""), ids, a, b)
            return got if len(got) >= 0.8 * (b - a + 1) else None

        got = ask(system, head + f"Cast:\n{people}\n\nStory: {saved['cast']['story']}\n\nGive the speaker of phrases "
                  f"{a} to {b}.", good, f"phrases {key}", 8000)
        if got:
            with lock:
                saved["blocks"][key] = got
                save()

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(block, [(ab, v) for v in range(VOTES) for ab in blocks(ph)]))
    stop.set()
    who, votes = majority([saved["blocks"][k] for k in sorted(saved["blocks"], key=lambda k: k.split("/")[1])])
    if len(who) < 0.5 * len(ph):
        raise SystemExit(f"GLM named the speaker of {len(who)} of {len(ph)} phrases only")
    split = sorted(i for i, cs in votes.items() if len(set(cs)) > 1)
    changed = by_voice(who, votes, fingerprints(ph, D, args.voiceprint_python)) if split and args.voiceprint_python \
        else {}
    who, missing = fill({**who, **changed}, ph)
    who, cast = split_others(who, ph, cast)
    labels = labels_of(who, ph)
    roles = describe(cast, labels)
    for i, u in enumerate(ph, 1):
        for w in u:
            w["speaker_diar"], w["speaker"] = w["speaker"], labels[who[i]]
    (D / "roles_log.json").write_text(json.dumps(dict(tries=saved["tries"], cast=saved["cast"]), ensure_ascii=False,
                                                 indent=1))
    (D / "roles.json").write_text(json.dumps(roles, ensure_ascii=False, indent=1))
    tmp = wpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(words, ensure_ascii=False))
    tmp.replace(wpath)
    n = Counter(who.values())
    (D / "line_cast.json").write_text(json.dumps(dict(  # last: its presence means the words are relabelled
        characters=[dict(c, label=labels.get(c["id"]), phrases=n.get(c["id"], 0)) for c in cast],
        story=saved["cast"]["story"], missing=missing, split=split, by_voice=sorted(changed),
        phrases=[dict(n=i, start=u[0]["start"], end=u[-1]["end"], diar=u[0]["speaker_diar"], label=labels[who[i]],
                      pitch=saved["pitch"][i - 1], text=join.join(w["word"].strip() for w in u))
                 for i, u in enumerate(ph, 1)]), ensure_ascii=False, indent=1))
    part.unlink()
    print(f"{len(ph)} phrases, {len(labels)} characters, {len(missing)} without an answer, "
          f"{len(split)} with different answers ({len(changed)} of them decided by the voice)")
    for k in sorted(roles):
        c = next(x for x, v in labels.items() if v == k)
        print(f"{k}: {roles[k]}   [{n[c]} phrases]")


if __name__ == "__main__":
    sys.exit(main())
