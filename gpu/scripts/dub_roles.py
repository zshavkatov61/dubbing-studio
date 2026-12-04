"""Who is who in an episode, for the translation prompt: one GLM request (with reasoning) reads the whole episode script
plus each speaker label's pitch-based gender guess and amount of speech, and names every speaker: name if heard, role /
relation to the others, gender. Speaker labels come from diarization, so one label may mix people or one person may
have two labels - the model says so in the description. Russian/English verbs and adjectives depend on the gender.
If the reasoning runs out of tokens before the answer (long episodes: the whole story is worked through), a second
request without reasoning gets those notes and only writes the list (2026-12-03: 14k tokens of notes -> list in 36 s).
Usage: dub_roles.py <set dir> [--src uz] [--max-tokens N] [--notes roles_log.json] [--extra JSON]
       (set dir with manifest.json from dub_episode_lines.py)
-> <set>/roles.json {label: "Name, role, a man|woman"} for dub_translate_scene.py --roles, + roles_log.json."""
import argparse
import json
import os
import re
import threading
import time
from pathlib import Path

from dub_text import SRC_LANG, episode_script
from glm_client import GLM

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("--src", default="", help="language of the episode (default: the manifest's, else uz)")
ap.add_argument("--model", default="GLM-5.3-Flash-NVFP4")
ap.add_argument("--max-tokens", type=int, default=0,
                help="0 = from GLM_TIMEOUT (300 s -> 10000 tokens; a key allowed any length -> 32000)")
ap.add_argument("--extra", default="", help='e.g. {"reasoning_effort": "low"}')
ap.add_argument("--notes", default="", help="roles_log.json of an earlier attempt that ran out of tokens: its reasoning "
                                             "goes in as analysis notes (no reasoning in this request)")
args = ap.parse_args()
if not args.max_tokens:  # ~37 tok/s with a margin; the whole-episode cast list needs 10-15k tokens of reasoning
    args.max_tokens = min(32000, int(37 * (float(os.environ.get("GLM_TIMEOUT", "300")) - 30)))
D = Path(args.set_dir)
m = json.loads((D / "manifest.json").read_text())
SRC = args.src or m.get("lang", "uz")
words = Path(m["source"]["transcript"])
words = words if words.is_absolute() else Path.home() / "stt_bench" / words
labels = {k: k for k in m["speakers"]}
script = episode_script(words, [], labels)
facts = "\n".join(f"- {k}: {v['lines']} lines, {v['speech_s']:.0f} s of speech, median pitch "
                  f"{v['median_f0_hz']} Hz -> voice sounds {v['gender_guess'] or 'unknown'}"
                  for k, v in m["speakers"].items())
CLUES = {"uz": "forms of address (aka, opa, oyi, dada, qizim, o'g'lim, kelin, ...), verb forms",
         "ru": "forms of address (name and patronymic, мама, сынок, ...), gendered verb and adjective endings",
         "ar": "forms of address and the gender of verbs and pronouns",
         "fr": "forms of address (monsieur, madame, maman, ...), gender agreement",
         "es": "forms of address (señor, señora, mamá, ...), gender agreement"}.get(SRC, "forms of address")
SYSTEM = (f"You prepare a cast list for dubbing a {SRC_LANG[SRC]} TV programme. Speaker labels come from automatic "
          "speaker diarization of speech-recognition output: a label is usually one person, but may mix two people "
          f"with similar voices, and short labels may be noise. Use names, {CLUES} and what happens to work out who "
          "each label is. Keep the reasoning short: settle each label on two or three clear clues, do not re-check the "
          "whole story.\n"
          'Reply with JSON only: {"speakers": [{"label": "SPK_00", "name": "... or null", "role": "short role and '
          'relation to the others, in English", "gender": "man|woman|boy|girl|unknown", "note": "only if the label '
          'seems to mix people"}]} with every label exactly once.')
USER = (f"Episode: {m['source'].get('episode')}\n\nSpeaker labels with pitch-based gender guess (high pitch can also be "
        f"a child or a teenage boy):\n{facts}\n\nFull episode script (timestamps, speaker labels):\n\n{script}")


def ask(user, extra, max_tokens):
    glm = GLM(args.model, workers=1, n_jobs=1, max_tokens=max_tokens, extra=extra)
    t0 = time.perf_counter()
    stop = threading.Event()

    def live():  # the whole-episode cast list reasons for minutes: show it is alive
        while not stop.wait(30):
            line = glm.live_summary()
            if line:
                print(f"  {line}", flush=True)

    threading.Thread(target=live, daemon=True).start()
    try:
        r = glm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    finally:
        stop.set()
        glm._lockf.close()                               # release the per-key lock for the next request
    msg = r["choices"][0]["message"]
    log = dict(model=args.model, extra=extra, seconds=round(time.perf_counter() - t0, 1), usage=r.get("usage"),
               finish=r["choices"][0].get("finish_reason"), content=msg.get("content"),
               reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "")
    content = re.sub(r"<think>.*?</think>", "", log["content"] or "", flags=re.S)
    mm = re.search(r"\{.*\}", content, re.S)
    try:
        return json.loads(mm.group(0))["speakers"], log
    except Exception:
        return None, log


def with_notes(notes):
    return (USER + "\n\nYour analysis notes from an earlier pass over this script (they stop before the answer; finish "
            f"them where needed):\n\n{notes}\n\nNow give the JSON for every label.")


LOW = {"reasoning_effort": "low"}
if args.notes:
    cast, log = ask(with_notes(json.loads(Path(args.notes).read_text())["reasoning"]), LOW, 3000)
else:
    cast, log = ask(USER, json.loads(args.extra) if args.extra else None, args.max_tokens)
tries = [log]
if cast is None and log["reasoning"]:                    # out of tokens while reasoning -> list from the notes
    print(f"no list after {log['seconds']} s ({log['finish']}); writing it from the reasoning notes", flush=True)
    cast, log = ask(with_notes(log["reasoning"]), LOW, 3000)
    tries.append(log)
if cast is None:                                         # last resort: no reasoning at all
    cast, log = ask(USER, LOW, 3000)
    tries.append(log)
(D / "roles_log.json").write_text(json.dumps(dict(tries=tries, cast=cast, speakers=m["speakers"]),
                                             ensure_ascii=False, indent=1))
if cast is None:
    raise SystemExit("no cast list from GLM (see roles_log.json)")
GEN = {"man": "a man", "woman": "a woman", "boy": "a boy", "girl": "a girl"}
roles = {}
for c in cast:
    if c.get("label") not in m["speakers"]:
        continue
    parts = [c.get("name") or None, c.get("role") or None, GEN.get(c.get("gender"))]
    desc = ", ".join(p for p in parts if p)
    if c.get("note"):
        desc += f" (note: {c['note']})"
    roles[c["label"]] = desc or c["label"]
for k, v in m["speakers"].items():                       # labels the model skipped: pitch-based gender only
    roles.setdefault(k, f"{k}, " + {"male": "a man", "female": "a woman"}.get(v.get("gender_guess"), "unknown"))
(D / "roles.json").write_text(json.dumps(roles, ensure_ascii=False, indent=1))
print(f"{sum(t['seconds'] for t in tries):.0f} s in {len(tries)} request(s)")
for k, v in roles.items():
    print(f"{k}: {v}   [{m['speakers'][k]['lines']} lines, {m['speakers'][k]['gender_guess']}]")
