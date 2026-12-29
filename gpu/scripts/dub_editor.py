"""What the studio's editor shows and plays of one dubbed episode, as files under <set>/editor/ (the GPU worker sends
them to the storage, the page reads them from there):

  editor/background.m4a          music and effects (the Demucs background stem)
  editor/voice.m4a               the original voices; with the background it is the original sound, and with the
                                 stretches of state.json's "mutes" silenced, what the dub keeps of it (laughter, songs)
  editor/peaks.bin               the outline of the original voice, 50 bytes a second (0-255)
  editor/<lang>/clips/*.flac     every dubbed line as it sits in the mix (dub_mix.py --editor)
  editor/<lang>/samples/*.flac   the clips the voices were cloned from
  editor/<lang>/takes/*.flac     every take of the lines voiced again in the editor
  editor/<lang>/state.json       the lines, who says them, their words, takes, samples and what a person changed

Every file but state.json is named by its content or a counter, so a name never means two things: the worker sends a
file once and the browser may keep it for good.

Usage (env: envs/dub; ffmpeg from ~/stt_bench/bin):
  dub_editor.py prepare <set> <lang> [--edits edits_<lang>.json]            after dub_mix.py --editor
  dub_editor.py state   <set> <lang> [--edits edits_<lang>.json]            after a line was voiced or placed again
  dub_editor.py take    <set> <lang> <line id> <n>                          the line goes back to its take number n"""
import argparse
import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import dub_edits
import numpy as np
import soundfile as sf
from dub_place import FF, PEAKS

ap = argparse.ArgumentParser()
ap.add_argument("action", choices=("prepare", "state", "take"))
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("rest", nargs="*")
ap.add_argument("--edits", default="")
args = ap.parse_args()
D, LANG = Path(args.set_dir), args.lang
TTS, ED = D / "tts" / LANG, D / "editor" / LANG
ED.mkdir(parents=True, exist_ok=True)


def flac(src, folder, stem):
    """A wav as FLAC under editor/<lang>/<folder>/, named <stem>.<crc of its samples>.flac -> the name from
    editor/<lang>/ (None: no such wav)."""
    if not Path(src).exists():
        return None
    y, sr = sf.read(str(src), dtype="int16", always_2d=True)
    y = y[:, 0] if y.shape[1] == 1 else y.mean(1).astype(np.int16)
    name = f"{folder}/{stem}.{zlib.crc32(y.tobytes()):08x}.flac"
    (ED / folder).mkdir(parents=True, exist_ok=True)
    if not (ED / name).exists():
        sf.write(ED / name, y, sr, format="FLAC", subtype="PCM_16")
    return name


def switch_take(line, n):
    """The line's file becomes its version n; its run says which take is in use and what that take is."""
    info = json.loads((TTS / "runs.json").read_text())
    r = next((r for r in info["runs"] if r["id"] == line), None)
    note = next((v for v in (r or {}).get("versions") or [] if v["n"] == n), None)
    src = TTS / "versions" / f"{line}.{n}.wav"
    if not note or not src.exists():
        raise SystemExit(f"{line} has no take {n}")
    shutil.copyfile(src, TTS / f"{line}.wav")
    r.update({k: note.get(k) for k in ("ref", "cer", "edge_misses", "heard", "audio_s", "text", "recipe", "squeak")})
    r["version"] = n
    (TTS / "runs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"{line}: take {n}")


def stems():
    """The two stems as the browser plays them, and the outline of the original voice. Once a job: the stems do not
    change."""
    root = D / "editor"
    for name, src, rate in (("background", "background_44k.wav", "128k"), ("voice", "vocals_44k.wav", "96k")):
        if not (root / f"{name}.m4a").exists():
            tmp = root / f"{name}.part.m4a"
            subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(D / "stems" / src), "-c:a", "aac", "-b:a", rate,
                            "-movflags", "+faststart", str(tmp)], check=True)
            tmp.rename(root / f"{name}.m4a")
    peaks = root / "peaks.bin"
    if not peaks.exists():
        n = 16000 // PEAKS
        with sf.SoundFile(str(D / "stems/vocals_16k.wav")) as f, open(peaks, "wb") as o:
            while len(y := f.read(n * PEAKS * 60, dtype="float32", always_2d=True)):
                y = np.abs(y.mean(1))
                k = len(y) // n
                top = y[:k * n].reshape(k, n).max(1) if k else np.zeros(0, np.float32)
                o.write(np.minimum(255, 255 * np.sqrt(top)).astype(np.uint8).tobytes())


def made_slug(c):
    """The file name dub_episode_tts.py gives a character's made voice."""
    slug = re.sub(r"[^a-z0-9]+", "_", c)[:40].strip("_")
    return slug if slug and c.isascii() else f"{slug or 'spk'}_{zlib.crc32(c.encode()):08x}"


def sample_of(ref, line, who):
    """The clip a take was cloned from, by the take's `ref`, its line and its character (the lowered name)
    -> (its key in the state, its wav, {kind, line, start, end}); (None, None, {}) when the ref says nothing.
    kind: mid / high / low / spare - the character's samples; picked - chosen by hand; dubbed - one of his own dubbed
    lines; made - a voice made from a description; own - the line itself (jobs voiced before 2026-12-26)."""
    kind, _, rest = (ref or "").partition(":")
    refs = TTS / "refs" if (TTS / "refs").is_dir() else TTS.parent / "refs"   # one folder for all languages before 2026-12-26

    def span(x):
        return dict(line=x["id"], start=x["start"], end=x["end"])

    if kind in ("mid", "high", "low", "spare") and rest in BY_ID:
        return ref, refs / f"{rest}.wav", dict(kind=kind, **span(BY_ID[rest]))
    if kind == "line" and rest in BY_ID:
        return ref, refs / "picked" / f"line_{rest}.wav", dict(kind="picked", **span(BY_ID[rest]))
    if kind == "clip" and rest:
        a, b = (float(v) for v in rest.split("-"))
        return ref, refs / "picked" / f"clip_{rest}.wav", dict(kind="picked", start=a, end=b)
    if kind in ("native", "anchor") and rest in BY_ID:
        return ref, TTS.parent / f"{kind}refs" / LANG / f"{rest}.wav", dict(kind="dubbed", line=rest)
    if ref == "made":
        return f"made:{who}", TTS.parent / "madevoices" / LANG / f"{made_slug(who)}.wav", dict(kind="made")
    if ref == "line" and line in BY_ID:
        return f"own:{line}", TTS.parent / "linerefs" / f"{line}.wav", dict(kind="own", **span(BY_ID[line]))
    if kind.startswith("speaker") and kind[7:].isdigit() and not rest:   # one of the six clips of its character
        n, ids = int(kind[7:]), (info.get("speaker_refs") or {}).get(who) or []
        slug = re.sub(r"[^a-z0-9]+", "_", who)[:40].strip("_") or "spk"
        both = (refs / f"{slug}_{n}.wav", TTS.parent / "refs" / f"{slug}_{n}.wav")  # the language has refs of its own
        wav = next((f for f in both if f.exists()), both[0])           # once a line was voiced again; the six stay
        x = BY_ID.get(ids[n] if n < len(ids) else clip_line(who, wav))
        return f"{kind}:{who}", wav, dict(kind="mid", **(span(x) if x else {}))
    return None, None, {}


_clip_lines = {}         # a clip's file -> its line: 309 takes of one episode named 63 clips


def clip_line(who, wav):
    """The line one of a character's six clips was cut from (a job voiced before 2026-12-26), None when it cannot be
    told. That voicing's list of them is not in runs.json any more once a line of the job was voiced again; the clip
    is the line's voice with 0.6 s around it (dub_episode_tts.clip), so it is his line of exactly that length.
    2026-12-28, "Rangsiz gullar": 309 of 565 takes were cloned from such clips and the editor could not say from
    which - of the 63 clips every one has one line of its length to the sample, the next nearest 2 ms off."""
    if not wav.exists():
        return None
    if str(wav) in _clip_lines:
        return _clip_lines[str(wav)]
    f = sf.info(str(wav))
    sr = f.samplerate

    def frames(x):
        return int(0.15 * sr) + int((x["end"] + 0.1) * sr) - int(max(0.0, x["start"] - 0.05) * sr) + int(0.3 * sr)

    off = sorted((abs(frames(x) - f.frames), x["id"]) for x in m["lines"] if then(x["speaker"]) == who)
    _clip_lines[str(wav)] = off[0][1] if off and off[0][0] <= 2 and (len(off) == 1 or off[1][0] > 2) else None
    return _clip_lines[str(wav)]


def then(label):
    """The character a label was when the episode was voiced: the cast's name for it (the editor may have given the
    line to somebody else since, and the label itself may have no line left)."""
    return dub_edits.character(ROLES.get(label) or ROLES.get(label.rstrip("?")) or "", label.rstrip("?")).lower()


if args.action == "take":
    switch_take(args.rest[0], int(args.rest[1]))
    raise SystemExit(0)
if args.action == "prepare":
    stems()

m = json.loads((D / "manifest.json").read_text())
EDITS = dub_edits.load(args.edits)
info = json.loads((TTS / "runs.json").read_text())
base = {r["id"]: r["text"] for r in json.loads((D / info["translations"]).read_text())["results"]
        if r["lang"] == LANG and r.get("text")}
lines, tr = dub_edits.apply(sorted(m["lines"], key=lambda x: x["start"]), base, EDITS)
BY_ID = {x["id"]: x for x in lines}
ROLES = dub_edits.roles(json.loads((D / "roles.json").read_text()) if (D / "roles.json").exists() else {}, EDITS)
runs = {r["id"]: r for r in info["runs"]}
kept, silent = set(info.get("kept_original") or []), set(info.get("silent") or [])
placed = json.loads((ED / "placed.json").read_text()) if (ED / "placed.json").exists() else {}
pitch = json.loads((TTS.parent / "pitch.json").read_text()) if (TTS.parent / "pitch.json").exists() else {}
src_key = "text_src" if "text_src" in m["lines"][0] else "text_uz"
before = {x["id"]: x for x in m["lines"]}

# characters: the cast's labels that are one person (the same name) are one character, as the voicing takes them
people, OF = dub_edits.cast(lines, ROLES)
for p in people.values():
    p.update(lines=0, voiced=0, speech_s=0.0)
for x in lines:
    p = people[OF[x["speaker"]]]
    p["lines"] += 1
    p["voiced"] += x["id"] in runs
    p["speech_s"] += x["end"] - x["start"]
samples = {}


def sample_key(ref, line, who):
    """The take's sample as an entry of `samples`, its clip as FLAC -> its key there, or None."""
    k, wav, what = sample_of(ref, line, who)
    if k and k not in samples:
        x = BY_ID.get(what.get("line") or "")
        words = None if not x else tr.get(x["id"]) if what["kind"] == "dubbed" else x.get(src_key)
        samples[k] = dict(file=flac(wav, "samples", re.sub(r"[^\w.-]+", "_", k)), text=words, **what)
    return k


for key, p in people.items():
    role = ROLES.get(p["id"]) or ROLES.get(p["id"].rstrip("?")) or ""
    p["gender"] = next((g for g in ("man", "woman") if role.strip().endswith(f", a {g}")), None)
    about = role.partition(",")[2].strip()
    p["about"] = about[: -len(f"a {p['gender']}")].rstrip(" ,") if p["gender"] else about  # said once, as the gender
    p["speech_s"] = round(p["speech_s"], 1)
    p["made"] = (info.get("made_voices") or {}).get(key)
    p["picked"] = next((s for lb in p["labels"] if (s := (EDITS["characters"].get(lb) or {}).get("sample"))), None)
    got = (info.get("samples") or {}).get(key) or {}
    p["samples"] = [sample_key(f"{'spare' if r == 'mid' and n else r}:{i}", i, key)
                    for r in ("mid", "high", "low") for n, i in enumerate(got.get(r) or []) if i in BY_ID]
    if not got and not p["made"]:                           # a job voiced before 2026-12-26: his six clips
        p["samples"] = [k for n in range(len((info.get("speaker_refs") or {}).get(key) or []))
                        if (k := sample_key(f"speaker{n}", "", key))]
    if p["made"]:
        p["samples"] = [sample_key("made", "", key)]
    hz = [pitch[x["id"]][2] for x in lines if OF.get(x["speaker"]) == key and (pitch.get(x["id"]) or [0, 0, None])[2]]
    p["pitch"] = round(float(np.median(hz))) if hz else None

out = []
for x in lines:
    i, e = x["id"], EDITS["lines"].get(x["id"]) or EDITS["added"].get(x["id"]) or {}
    r, key = runs.get(i), OF.get(x["speaker"])
    spec = dub_edits.picked(x, EDITS)
    gain, tone = dub_edits.tuning(x, EDITS)
    voiced = bool(r and r.get("error") is None)
    # what the pipeline does with the line when nobody says otherwise: keeps its original sound (and why), or dubs it
    why = "song" if x.get("song") else "silent" if i in silent else "sound" if i in kept and not x["mode"] else None
    auto = "original" if why else "dub" if tr.get(i) else "none"
    state = x["mode"] or ("dub" if x.get("force") else auto)
    mid = (x["start"] + x["end"]) / 2
    row = dict(id=i, start=round(x["start"], 3), end=round(x["end"], 3), at=round(x["at"], 3), until=round(x["until"], 3),
               label=x["speaker"], label0=(before.get(i) or x)["speaker"], speaker=people[key]["id"],
               src=x.get(src_key) or "", src0=(before.get(i) or {}).get(src_key) or "",
               text=tr.get(i) or "", base=base.get(i) or "", auto=auto, why=why,
               state=state if state != "dub" or voiced else "todo", gain=gain, pitch=tone, picked=spec,
               muted=any(a <= mid <= b for a, b in placed.get("mutes") or []),  # the mix silences the original here
               flags=[f for f in ("read", "added") if x.get(f)] + [f for f in ("phone", "made") if (r or {}).get(f)],
               hz=(pitch.get(i) or [0, 0, None])[2])
    if voiced:
        unclear = (r.get("cer") is not None and r["cer"] > info.get("max_cer", 0.15)) or bool(r.get("edge_misses"))
        # what the take in use was made from: the page marks the line when that is no longer what the line is
        was = r.get("recipe") or dub_edits.recipe(before.get(i) or x, base.get(i) or "", None, 1.0)
        # ... and from whose clip: a take made before the line was given to another character is still the voice of
        # the one it was made for (2026-12-28: a line moved to Barno showed Barno's clip, the voice picker took that
        # one, and six lines were dubbed with a voice the line it was "taken from" does not have)
        whose = OF.get(was["speaker"]) or then(was["speaker"])
        row["take"] = dict(n=r.get("version") or 1, ref=r.get("ref"), sample=sample_key(r.get("ref"), i, whose),
                           cer=r.get("cer"), heard=r.get("heard"), audio_s=r.get("audio_s"), unclear=unclear,
                           sim=r.get("voice_sim"), recipe=was, again_error=r.get("again_error"))
        row["versions"] = [dict(n=v["n"], file=flac(TTS / "versions" / f"{i}.{v['n']}.wav", "takes", f"{i}.{v['n']}"),
                                ref=v.get("ref"), cer=v.get("cer"), heard=v.get("heard"), text=v.get("text"),
                                recipe=v.get("recipe"), made_at=v.get("made_at")) for v in r.get("versions") or []]
    elif r:
        row["error"] = r.get("error")
    if i in (placed.get("lines") or {}):
        row["clip"] = placed["lines"][i]
    out.append(row)

duration = sf.info(str(D / "stems/vocals_16k.wav")).duration
state = dict(lang=LANG, src=m.get("lang"), title=m["source"].get("episode") or m.get("name"), duration=round(duration, 2),
             background="../background.m4a", voice="../voice.m4a", peaks=dict(file="../peaks.bin", per_s=PEAKS),
             mutes=placed.get("mutes") or [], scale=placed.get("scale") or 1.0,
             characters=sorted(people.values(), key=lambda p: -p["lines"]), lines=out, samples=samples,
             labels={label: people[key]["id"] for label, key in OF.items()},
             spent=sorted(i for i in runs if i not in BY_ID),  # ids of added lines that are gone: never given again
             counts=dict(lines=len(out), dubbed=sum(1 for r in out if r["state"] == "dub"),
                         todo=sum(1 for r in out if r["state"] == "todo"),
                         unclear=sum(1 for r in out if (r.get("take") or {}).get("unclear"))))
(ED / "state.json").write_text(json.dumps(state, ensure_ascii=False))
print({**state["counts"], "characters": len(people), "samples": len(samples)})
