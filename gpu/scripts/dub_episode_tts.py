"""Voice every translated line of an episode with OmniVoice (the setup chosen on the Taqdirlar test set: the original
line itself is the voice + emotion reference, duration = the line's slot).
Reference per line: its own Demucs voice stem when the line is >= --min-ref seconds (voice and emotion of that very
moment); shorter lines use the speaker's reference = their longest clean line of 3-12 s (a 0.5 s "ha" clones badly).
A line that fails (OOM, empty output) is retried once with the speaker reference, then left silent and reported.
Resumable: lines already in <set>/tts/<lang>/ are kept (delete the folder to redo).
Usage: dub_episode_tts.py <set dir> <lang> [--translations translate_<tag>_log.json] [--limit N]   (env: envs/omnivoice)
-> <set>/tts/<lang>/<Lxxx>.wav (24 kHz) + <set>/tts/<lang>/runs.json"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("lang")
ap.add_argument("--translations", default="", help="translate_<tag>_log.json (default: the newest one in the set)")
ap.add_argument("--min-ref", type=float, default=2.0, help="shorter lines are voiced from the speaker reference")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
D = Path(args.set_dir)
m = json.loads((D / "manifest.json").read_text())
TR = Path(args.translations) if args.translations else max(D.glob("translate_*_log.json"), key=lambda p: p.stat().st_mtime)
tr = {r["id"]: r["text"] for r in json.loads(TR.read_text())["results"] if r["lang"] == args.lang and r.get("text")}
OUT = D / "tts" / args.lang
OUT.mkdir(parents=True, exist_ok=True)
voc, SR_IN = sf.read(str(D / "stems/vocals_16k.wav"), dtype="float32")
src_key = "text_src" if "text_src" in m["lines"][0] else "text_uz"


def clip(x, pad=(0.05, 0.1)):
    a, b = max(0.0, x["start"] - pad[0]), x["end"] + pad[1]
    return voc[int(a * SR_IN):int(b * SR_IN)]


# speaker reference: a line of 3-12 s, the longest up to 8 s, louder one on ties (else the speaker's longest line)
REF = {}
for spk in m["speakers"]:
    xs = [x for x in m["lines"] if x["speaker"] == spk and 3.0 <= x["dur"] <= 12.0]
    if not xs:
        xs = sorted((x for x in m["lines"] if x["speaker"] == spk), key=lambda x: -x["dur"])[:1]
    if xs:
        best = max(xs, key=lambda x: (min(x["dur"], 8.0), float(np.sqrt(np.mean(clip(x) ** 2)))))
        p = OUT.parent / "refs" / f"{spk}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, clip(best), SR_IN)
        REF[spk] = (str(p), best[src_key], best["id"])

jobs = []
for x in m["lines"][: args.limit or None]:
    if x["id"] not in tr:
        continue
    own = x["dur"] >= args.min_ref
    if own:
        p = OUT.parent / "linerefs" / f"{x['id']}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            sf.write(p, clip(x), SR_IN)
        ref = (str(p), x[src_key])
    else:
        ref = REF.get(x["speaker"], (None, None))[:2]
    jobs.append(dict(id=x["id"], text=tr[x["id"]], ref=ref, spk_ref=REF.get(x["speaker"], (None, None))[:2],
                     target_s=max(0.6, x["dur"]), own_ref=own))
old = {}
if (OUT / "runs.json").exists():
    old = {r["id"]: r for r in json.loads((OUT / "runs.json").read_text())["runs"]}
todo = [j for j in jobs if not ((OUT / f"{j['id']}.wav").exists() and old.get(j["id"], {}).get("error") is None)]
print(f"{len(jobs)} lines with a {args.lang} translation, {len(todo)} to voice, translations from {TR.name}", flush=True)

from omnivoice import OmniVoice  # noqa: E402

t0 = time.perf_counter()
tts = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
SR = tts.sampling_rate
LANG = {"ar": "arb"}.get(args.lang, args.lang)
print(f"loaded in {time.perf_counter() - t0:.1f} s, {SR} Hz", flush=True)


def synth(text, ref, dur):
    return np.asarray(tts.generate(text=text, language=LANG, ref_audio=ref[0], ref_text=ref[1], duration=dur)[0],
                      dtype=np.float32).reshape(-1)


runs = dict(old)
t1 = time.perf_counter()
for k, j in enumerate(todo):
    t = time.perf_counter()
    y, err, used = np.zeros(0, np.float32), None, "line" if j["own_ref"] else "speaker"
    for ref in ([j["ref"], j["spk_ref"]] if j["own_ref"] else [j["spk_ref"]]):
        if not ref[0]:
            continue
        try:
            y = synth(j["text"], ref, j["target_s"])
            err = None if len(y) else "empty output"
        except Exception as e:                          # OOM / model error: retry with the speaker reference
            err = f"{type(e).__name__}: {e}"[:300]
            torch.cuda.empty_cache()
        if len(y):
            break
        used = "speaker"
    if len(y):
        sf.write(OUT / f"{j['id']}.wav", y, SR)
    runs[j["id"]] = dict(id=j["id"], ref=used, gen_s=round(time.perf_counter() - t, 2), audio_s=round(len(y) / SR, 2),
                         target_s=j["target_s"], error=err if not len(y) else None)
    if k % 50 == 0 or not len(y):
        print(f"  {k + 1}/{len(todo)} {j['id']} {runs[j['id']]}", flush=True)
info = dict(lang=args.lang, translations=TR.name, sample_rate=SR, lines=len(jobs), voiced=sum(1 for r in runs.values() if r["error"] is None),
            failed=[r["id"] for r in runs.values() if r["error"]], gen_s=round(time.perf_counter() - t1, 1),
            speaker_refs={k: v[2] for k, v in REF.items()}, runs=sorted(runs.values(), key=lambda r: r["id"]))
(OUT / "runs.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
print({k: v for k, v in info.items() if k != "runs"})
