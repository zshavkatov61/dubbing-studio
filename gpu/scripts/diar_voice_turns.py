"""Voice turns the diarization missed: a short exchange with no long pause ("I bought this for you." - 0.6 s -
"Thank you.") can come out as ONE speaker's turn, because CAM++ looks at ~1.5 s windows. Both sentences were then one
line of the wrong character and dubbed in his voice (2026-12-10, Solo Leveling S3E3 2:10: a girl and a boy voiced as
the orc chieftain).
Inside one speaker's run of words (gaps < 0.8 s), split at sentence ends with a pause >= 0.15 s; where the median
pitch of neighbouring sentences jumps >= 1.6x, every sentence of the run is checked on the voice stem:
  * a speaker whose pitch fits (within 1.35x) and whose voice (CAM++, mean of their other runs >= 1 s) is closer than
    the run's own label (+0.03, and >= 0.25) takes the sentence's words;
  * else, a sentence whose voice is far from its label (< 0.30) and whose pitch is >= 1.6x off the label's usual
    pitch gets a new label of its own (voiced from its own clip later, never from the label's character).
A pitch jump alone is not enough: a comedian doing his mother's voice keeps his label (2026-12-10, measured on all 7
jobs: his impressions are 0.36-0.83 like himself and <= 0.27 like anyone else; changed: S3E3 2:10 -> Jinah and Jinwoo,
one male "Bay bay baybay" in a woman's Uzbek line, one squeal in an Uzbek show).
Usage: diar_voice_turns.py <speaker_words json> <voice stem 16 kHz>   (env: envs/nemotron)
-> the words file rewritten in place (the original kept as <name>.before_voice_turns.json) + voice_turns.json beside."""
import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import sherpa_onnx
import soundfile as sf

RUN_GAP = 0.8       # the line builder's gap: one speaker's words closer than this are one line
SENT_PAUSE = 0.15   # a sentence end followed by at least this pause can be a turn
JUMP = 1.6          # median pitch ratio of neighbouring sentences that makes a run suspect
FIT = 1.35          # pitch ratio within which a speaker can have said a sentence
MARGIN = 0.03       # another speaker's voice must be this much closer than the label's
MIN_SIM = 0.25      # ... and at least this close
FAR = 0.30          # below this a sentence is not the label's voice at all
MIN_PART = 0.4      # shorter sentences are left as they are (s)

W_PATH, STEM = Path(sys.argv[1]), Path(sys.argv[2])
OUT = W_PATH.parent / "voice_turns.json"
words = json.loads(W_PATH.read_text())
y, sr = sf.read(str(STEM), dtype="float32")
y = y.mean(1) if y.ndim > 1 else y
ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
    model=str(Path.home() / "stt_bench/diar/models/campp.onnx"), num_threads=4))


def seg(a, b):
    return y[int(a * sr):int(b * sr)]


def emb(a, b):
    st = ex.create_stream()
    st.accept_waveform(sr, seg(a, b))
    st.input_finished()
    e = np.array(ex.compute(st))
    return e / (np.linalg.norm(e) + 1e-9)


def voiced_f0(a, b):
    f, v, _ = librosa.pyin(seg(a, b), fmin=60, fmax=500, sr=sr, frame_length=1024)
    return f[v & ~np.isnan(f)]


def f0(a, b):
    f = voiced_f0(a, b)
    return float(np.median(f)) if len(f) >= 12 else None


def ratio(a, b):
    return max(a, b) / min(a, b)


order = sorted(range(len(words)), key=lambda i: words[i]["start"])
runs, cur = [], []
for i in order:
    w = words[i]
    if not w.get("word", "").strip():
        continue
    if cur and (w["speaker"] != words[cur[-1]]["speaker"] or w["start"] - words[cur[-1]]["end"] >= RUN_GAP):
        runs.append(cur)
        cur = []
    cur.append(i)
if cur:
    runs.append(cur)
span = lambda r: (words[r[0]]["start"], words[r[-1]]["end"])  # noqa: E731


def sentences(r):
    parts, cur = [], []
    for k, i in enumerate(r):
        cur.append(i)
        if k + 1 < len(r) and re.search(r"[.?!…。？！]$", words[i]["word"].strip()) \
                and words[r[k + 1]]["start"] - words[i]["end"] >= SENT_PAUSE:
            parts.append(cur)
            cur = []
    parts.append(cur)
    return [p for p in parts if p]


# suspect runs first (cheap: pitch only); voices are computed only when there is one
suspects = []
for ri, r in enumerate(runs):
    parts = sentences(r)
    if len(parts) < 2:
        continue
    pf = [f0(*span(p)) if span(p)[1] - span(p)[0] >= MIN_PART else None for p in parts]
    if any(pf[k] and pf[k - 1] and ratio(pf[k], pf[k - 1]) >= JUMP for k in range(1, len(parts))):
        suspects.append((ri, parts, pf))

changes = []
if suspects:
    by = {}
    for ri, r in enumerate(runs):
        a, b = span(r)
        if b - a >= 1.0:
            by.setdefault(words[r[0]]["speaker"], []).append(ri)
    E = {ri: emb(*span(runs[ri])) for ii in by.values() for ri in ii}
    F = {}
    for spk, ii in by.items():  # the label's usual pitch: up to 40 s of its longest runs
        fs, took = [], 0.0
        for ri in sorted(ii, key=lambda ri: span(runs[ri])[0] - span(runs[ri])[1]):
            if took >= 40:
                break
            fs += list(voiced_f0(*span(runs[ri])))
            took += span(runs[ri])[1] - span(runs[ri])[0]
        F[spk] = float(np.median(fs)) if fs else None

    def centroid(spk, skip):
        vs = [E[ri] for ri in by.get(spk, []) if ri != skip]
        if not vs:
            return None
        c = np.mean(vs, 0)
        return c / np.linalg.norm(c)

    taken = {int(m.group(1)) for w in words if (m := re.match(r"SPK_(\d+)$", str(w.get("speaker", ""))))}
    new_no = max(taken | {89}) + 1  # new labels SPK_90, SPK_91, ... never clash with the diarization's
    for ri, parts, pf in suspects:
        own = words[runs[ri][0]]["speaker"]
        own_c = centroid(own, ri)
        for p, pfi in zip(parts, pf):
            a, b = span(p)
            if pfi is None or own_c is None:
                continue
            e = emb(a, b)
            own_s = float(e @ own_c)
            fits = [(float(e @ c), s) for s in by if s != own and F.get(s) and ratio(pfi, F[s]) <= FIT
                    and (c := centroid(s, ri)) is not None]
            best = max(fits, default=None)
            text = " ".join(words[i]["word"] for i in p)
            entry = dict(start=round(a, 2), end=round(b, 2), text=text, was=own, f0=round(pfi),
                         own_f0=F.get(own) and round(F[own]), own_sim=round(own_s, 2))
            if best and best[0] >= own_s + MARGIN and best[0] >= MIN_SIM:
                new = best[1]
                entry.update(to=new, sim=round(best[0], 2), why="another speaker's voice and pitch")
            elif own_s < FAR and F.get(own) and ratio(pfi, F[own]) >= JUMP:
                new = f"SPK_{new_no}"
                new_no += 1
                entry.update(to=new, why="not this speaker's voice; no other speaker fits")
            else:
                continue
            for i in p:
                words[i]["speaker"] = new
                words[i]["speaker_was"] = own
            changes.append(entry)
            print(f"  {a:7.1f}-{b:6.1f} {own} -> {new} ({entry['why']}): {text[:70]}", flush=True)

if changes:
    backup = W_PATH.with_suffix(".before_voice_turns.json")
    if not backup.exists():
        backup.write_text(W_PATH.read_text())
    tmp = W_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(words, ensure_ascii=False))
    tmp.replace(W_PATH)
OUT.write_text(json.dumps(dict(runs=len(runs), suspect_runs=len(suspects), changed=changes,
                               rules=dict(jump=JUMP, fit=FIT, margin=MARGIN, min_sim=MIN_SIM, far=FAR)),
                          ensure_ascii=False, indent=1))
print(f"{len(runs)} runs, {len(suspects)} with a pitch jump between sentences, {len(changes)} sentences moved")
