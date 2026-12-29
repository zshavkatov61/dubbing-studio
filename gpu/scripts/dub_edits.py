"""What a person changed in the studio's editor, laid over the episode's lines (dub_episode_tts.py, dub_mix.py,
dub_editor.py). The manifest and the translation stay as the pipeline made them; the edits are a file next to them:

<set>/edits_<lang>.json
  {"lines": {"L012": {"text": "...",                        the line's words in this language
                      "src": "...",                         its original words, as a person corrected the recognition
                      "speaker": "CHR_03",                  another character says it
                      "sample": {"line": "L040"} | {"start": 61.2, "end": 65.0, "text": "..."},  cloned from this clip
                      "mode": "original" | "mute" | "dub",  not dubbed: the original sound stays / silence; "dub":
                                                            voiced although the pipeline kept its original (a song)
                      "at": 31.4, "until": 34.0,            where the dub sits on the timeline (default: the line's own)
                      "gain": 2.0,                          dB on top of the loudness of the original line
                      "pitch": 0.94,                        the take's pitch, times
                      "audio": {"head": 0.2, "tail": 0.4,   the take's own sound, edited: s cut at its start / its end,
                                "cuts": [[1.2, 1.5]],       pieces taken out, pieces silenced (s of the take at its own
                                "mutes": [[2.0, 2.1]],      speed, the silence at its ends dropped), its tempo, fades in s
                                "speed": 1.1, "fade_in": 0.05, "fade_out": 0.2},   (dub_place.place)
                      "hidden": true},                      (with "mode": "mute") the line is gone: split in two, or its
                                                            stretch was recognised again and other lines stand there
   "added": {"N001": {"start": 70.0, "end": 72.5, "speaker": "CHR_03", "text": "...", "text_src": "...",
                      "mode": "original"}},                 (optional) not dubbed: the original sound stays there
                                                            lines the recognition missed (N: added by hand, R: a stretch
                                                            recognised again, dub_redo.py); "text" is empty until the
                                                            line is translated
   "characters": {"CHR_03": {"sample": {"line": "L040"}}},  the clip all his lines are cloned from
   "roles": {"NEW_1": "Guard, a man"}}                      characters the cast step did not name

A line keeps `start` / `end` - where its original words are - whatever the editor moved: its pitch, its voice and the
words to mute are measured there; `at` / `until` say where the dub goes. numpy-free: the web tests load it too."""
import json
from pathlib import Path

MODES = ("original", "mute")
LINE_KEYS = ("text", "src", "speaker", "sample", "mode", "at", "until", "gain", "pitch", "audio", "hidden")


def load(path):
    """The edits file as a dict with every section present ({} when there is no file)."""
    p = Path(path) if path else None
    data = json.loads(p.read_text()) if p and p.exists() else {}
    return {"lines": data.get("lines") or {}, "added": data.get("added") or {},
            "characters": data.get("characters") or {}, "roles": data.get("roles") or {}}


def apply(lines, tr, edits, untranslated=False):
    """(the episode's lines with the edits on them, sorted by where their words are; {line id: its words to voice}).
    Every line gets `at` / `until` (where its dub sits) and `mode` (None: dubbed); an added line is a line like the
    others, marked "added": dubbed, or left as the original sound of its stretch. untranslated: the added lines that
    have no words in this language yet are lines too (the translation is what is asked for; nothing can voice them).
    Neither argument is changed."""
    out, words = [], dict(tr)
    for x in lines:
        e = edits["lines"].get(x["id"]) or {}
        x = {**x, "at": x["start"], "until": x["end"], "mode": e.get("mode") if e.get("mode") in MODES else None,
             "force": e.get("mode") == "dub"}
        if "at" in e or "until" in e:                                 # moved or trimmed by hand
            x["at"] = float(e.get("at", x["start"]))
            x["until"] = max(x["at"] + 0.2, float(e.get("until", x["at"] + (x["end"] - x["start"]))))
        if e.get("speaker"):
            x["speaker"] = e["speaker"]
        if (e.get("src") or "").strip():                              # the recognition's words, corrected by hand
            src = e["src"].strip()
            x.update({"text_src": src, "src_edited": True}, **({"text_uz": src} if "text_uz" in x else {}))
        if e.get("hidden"):
            x["hidden"] = True
        if (e.get("text") or "").strip():
            words[x["id"]] = e["text"].strip()
        out.append(x)
    for i, e in sorted(edits["added"].items()):
        start, end, said = float(e["start"]), float(e["end"]), (e.get("text") or "").strip()
        # left as the original: the sound of the episode stays there - a scream the voice cannot give - with or
        # without words (2026-12-29: the page played the original for such a line and the mix went on dubbing it)
        as_it_is = e.get("mode") == "original"
        if end - start < 0.2 or e.get("mode") == "mute" or not (said or untranslated or as_it_is):
            continue
        out.append({"id": i, "speaker": e.get("speaker") or "NEW", "start": start, "end": end,
                    "dur": round(end - start, 2), "text_src": e.get("text_src") or "", "text_uz": e.get("text_src") or "",
                    "added": True, "at": start, "until": end, "mode": "original" if as_it_is else None,
                    "force": not as_it_is})
        if said:
            words[i] = said
    return sorted(out, key=lambda x: (x["start"], x["id"])), words


def inside(lines, a, b, dub=False):
    """The lines of a stretch a..b of the timeline: those whose middle is in it - of their original words, or
    (dub=True) of where their dub sits. Hidden lines are nobody's."""
    k = ("at", "until") if dub else ("start", "end")
    return [x for x in lines if not x.get("hidden") and a <= (x[k[0]] + x[k[1]]) / 2 <= b]


def fresh_id(prefix, used):
    """The next id of an added line: `prefix` and a number no line ever had (a line voiced and then taken away
    leaves its takes behind; a new line under its name would inherit them)."""
    n = max((int(i[len(prefix):]) for i in used if i.startswith(prefix) and i[len(prefix):].isdigit()), default=0)
    return f"{prefix}{n + 1:03d}"


def roles(cast, edits):
    """The cast (label -> "Name, who he is, a man") with the characters the editor added."""
    return {**cast, **{k: v for k, v in edits["roles"].items() if v}}


def character(role, label):
    return role.split(",")[0].strip() or label


def cast(lines, roles):
    """The characters of the episode: the cast's labels that are one person (the same name) are one character, as
    the voicing takes them -> ({key: {"id": his first label, "name", "labels": [...]}}, {label: key}); key = the
    name, lowered. A character the editor added and nobody speaks as yet is there too."""
    people = {}
    for x in lines:
        label = x["speaker"]
        name = character(roles.get(label) or roles.get(label.rstrip("?")) or "", label.rstrip("?"))
        p = people.setdefault(name.lower(), {"id": label, "name": name, "labels": []})
        if label not in p["labels"]:
            p["labels"].append(label)
    for label, role in roles.items():
        name = character(role, label)
        people.setdefault(name.lower(), {"id": label, "name": name, "labels": [label]})
    return people, {label: key for key, p in people.items() for label in p["labels"]}


def picked(x, edits):
    """The clip a line is to be cloned from, when a person chose one - for the line itself, else for everything its
    character says; None: the pipeline chooses."""
    own = (edits["lines"].get(x["id"]) or edits["added"].get(x["id"]) or {}).get("sample")
    return own or (edits["characters"].get(x["speaker"]) or {}).get("sample") or None


def tuning(x, edits):
    """(dB to add to the line's loudness, times to move its pitch by) as set by hand; (0, 1) when not."""
    e = edits["lines"].get(x["id"]) or edits["added"].get(x["id"]) or {}
    return float(e.get("gain") or 0.0), float(e.get("pitch") or 1.0)


def shaping(x, edits):
    """What a person did to the sound of the line's take ({} when nothing): dub_place.place's `shape`. It does not make
    the take stale: the same take is put in the mix another way."""
    e = edits["lines"].get(x["id"]) or edits["added"].get(x["id"]) or {}
    return e.get("audio") or {}


def recipe(x, text, sample, pitch):
    """What a take was made from: when any of it differs from the line as it is now, the take is stale."""
    return {"text": text, "speaker": x["speaker"], "sample": sample, "pitch": round(float(pitch), 3)}
