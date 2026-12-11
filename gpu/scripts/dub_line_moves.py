"""Lines the diarization gave to the wrong label, found from the script: after the cast list (dub_roles.py), one GLM
request reads every numbered line with its label and the cast, and names only the lines clearly said by the character
of ANOTHER label - a self-introduction, the speaker's own name, a summons only that character does, the second half
of a sentence another label began. Each move is applied to the line and its words (the translation script is built
from the words), unless the line's pitch does not fit the new label (>= 1.6x off its median pitch: a girl's line is
never given to a man's label).
2026-12-10, Solo Leveling S3E3: 3D-Speaker mixed Jinwoo and the orc chieftain in two labels; the cast step even wrote
it in its notes ("'To my sister, full speed' sounds like Jinwoo bleeding in", "also catches the 'I'm Gurokantaru'
self-introduction"), but the voicing pools references by label, so Jinwoo spoke with the orc's voice in five places.
A failure here (no answer, bad JSON) changes nothing and never fails the step.
Usage: dub_line_moves.py <set dir>   (env: envs/dub; after dub_roles.py) -> manifest.json and the speaker words updated,
<set>/line_moves.json (the moves, the ones refused, the request log)"""
import json
import re
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from glm_client import GLM

D = Path(sys.argv[1])
MODEL = "GLM-5.3-Flash-NVFP4"
PITCH_OFF = 1.6      # a line this far from the new label's median pitch is not moved
MAX_SHARE = 0.25     # more moves than this share of the lines = the model misread the task: none are applied
m = json.loads((D / "manifest.json").read_text())
roles = json.loads((D / "roles.json").read_text())
lines = m["lines"]
labels = sorted(m["speakers"])
out: dict = {"moves": [], "refused": [], "log": None}


def mmss(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


SYSTEM = ("You check the speaker labels of a dubbing script. Labels come from automatic diarization, which sometimes "
          "gives a line to the wrong label, so a character can speak under another character's label. Given the cast "
          "(label -> character) and every numbered line, list ONLY the lines that are clearly said by the character of "
          "ANOTHER label: the speaker names himself or introduces himself, is addressed in a way only that character "
          "is, gives a command or summons only that character gives, or the line is the second half of a sentence "
          "another label began a moment before. A line that fits its label, or that you are not sure about, is left "
          "alone; most lines are right. Reply with JSON only: "
          '{"moves": [{"id": "L012", "to": "SPK_03", "why": "short reason"}]} (an empty list if nothing is clear).')
cast = "\n".join(f"- {k}: {roles.get(k, k)}" for k in labels)
script = "\n".join(f"{x['id']} [{mmss(x['start'])}] {x['speaker']}: {x['text_src']}" for x in lines)
USER = f"Cast:\n{cast}\n\nLines (id, time, label, text):\n{script}"

try:
    glm = GLM(MODEL, workers=1, n_jobs=1, max_tokens=6000, extra={"reasoning_effort": "low"})
    t0 = time.perf_counter()
    r = glm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}])
    msg = r["choices"][0]["message"]
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S)
    out["log"] = dict(model=MODEL, seconds=round(time.perf_counter() - t0, 1), usage=r.get("usage"),
                      finish=r["choices"][0].get("finish_reason"), content=msg.get("content"))
    rl = D / "roles_log.json"  # the request is counted with the cast step's (LLM usage per job)
    if rl.exists():
        log = json.loads(rl.read_text())
        log.setdefault("tries", []).append(dict(out["log"], purpose="line moves"))
        rl.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    found = re.search(r"\{.*\}", content, re.S)
    proposed = (json.loads(found.group(0)).get("moves") or []) if found else []
except Exception as e:  # never fail the cast step for this
    out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    proposed = []

by_id = {x["id"]: x for x in lines}
voc = None
if proposed:
    voc, sr = sf.read(str(D / "stems/vocals_16k.wav"), dtype="float32")
    voc = voc.mean(1) if voc.ndim > 1 else voc


def line_f0(x):
    f, v, _ = librosa.pyin(voc[int(x["start"] * sr):int(x["end"] * sr)], fmin=60, fmax=500, sr=sr, frame_length=1024)
    f = f[v & ~np.isnan(f)]
    return float(np.median(f)) if len(f) >= 8 else None


good = []
for mv in proposed:
    x, to = by_id.get(str(mv.get("id"))), str(mv.get("to"))
    why = str(mv.get("why") or "")[:200]
    if x is None or to not in m["speakers"] or to == x["speaker"]:
        out["refused"].append(dict(mv, reason="unknown line or label, or no change"))
        continue
    f, lf = line_f0(x), m["speakers"][to].get("median_f0_hz")
    if f and lf and max(f, lf) / min(f, lf) >= PITCH_OFF:
        out["refused"].append(dict(id=x["id"], to=to, why=why, reason=f"pitch {f:.0f} Hz vs {to}'s {lf:.0f} Hz"))
        continue
    good.append((x, to, why))
if len(good) > max(4, MAX_SHARE * len(lines)):
    out["refused"] += [dict(id=x["id"], to=to, why=why, reason="too many moves proposed") for x, to, why in good]
    good = []

if good:
    wpath = Path(m["source"]["transcript"])
    wpath = wpath if wpath.is_absolute() else Path.home() / "stt_bench" / wpath
    words = json.loads(wpath.read_text())
    for x, to, why in good:
        was = x["speaker"]
        for w in words:  # the translation script is built from these: the line keeps its marker under the new label
            if w.get("speaker") == was and x["start"] - 0.05 <= w["start"] and w["end"] <= x["end"] + 0.05:
                w["speaker"], w["speaker_was"] = to, was
        x["speaker"], x["speaker_was"] = to, was
        out["moves"].append(dict(id=x["id"], was=was, to=to, text=x["text_src"], why=why))
        print(f"  {x['id']} {mmss(x['start'])} {was} -> {to}: {x['text_src'][:60]!r} ({why})", flush=True)
    for path, data in ((wpath, words), (D / "manifest.json", m)):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=None if path == wpath else 1))
        tmp.replace(path)
(D / "line_moves.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(f"{len(proposed)} moves proposed, {len(out['moves'])} applied, {len(out['refused'])} refused"
      + (f" ({out['error']})" if out.get("error") else ""))
