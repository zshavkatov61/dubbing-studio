"""Second opinion on what was said: faster-whisper large-v3 hears every line again (the mix, 0.2 s of context each
side). Where it disagrees strongly with the main ASR (CER > ALT_CER), the line gets text_alt and the translator
sees both (2026-12-08: a dragon's distorted roar was "Power! Power! Stop! I'm in power!" to Qwen3-ASR and "Show him!
Show him my star! I will kill you all!" to Whisper; the translation of the first was nonsense).
Not for Uzbek (Whisper does not know it) or Arabic (Whisper is the main ASR there).
Usage: dub_asr_alt.py <set dir> --lang en   (env: envs/fw) -> text_alt in <set>/manifest.json, asr_alt stats"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

ap = argparse.ArgumentParser()
ap.add_argument("set_dir")
ap.add_argument("--lang", required=True)
args = ap.parse_args()
ALT_CER = 0.4
D = Path(args.set_dir)
m = json.loads((D / "manifest.json").read_text())
mix_path = Path(m["source"].get("audio", "")) / "audio_16k.wav"
y, sr = sf.read(str(mix_path), dtype="float32")
snap = next((Path.home() / "stt_bench/models/hf/hub/models--Systran--faster-whisper-large-v3/snapshots").iterdir())
asr = WhisperModel(str(snap), device="cuda", compute_type="float16")


def norm(s):
    s = unicodedata.normalize("NFKC", s.lower())
    return re.sub(r"[^\w]+", "", s)


def cer(a, b):
    a, b = norm(a), norm(b)
    if not a:
        return 0.0 if not b else 1.0
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[len(b)] / len(a)


n_alt = 0
for x in m["lines"]:
    seg = y[int(max(0.0, x["start"] - 0.2) * sr):int((x["end"] + 0.2) * sr)]
    segs, _ = asr.transcribe(seg, language=args.lang, beam_size=5, condition_on_previous_text=False, vad_filter=False)
    alt = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.6).strip()
    x.pop("text_alt", None)
    if alt and cer(x["text_src"], alt) > ALT_CER:
        x["text_alt"] = alt
        n_alt += 1
        print(f"  {x['id']}: {x['text_src']!r} / Whisper: {alt!r}", flush=True)
m["asr_alt"] = dict(engine="faster-whisper large-v3", max_cer=ALT_CER, lines=len(m["lines"]), disagree=n_alt)
tmp = D / "manifest.json.tmp"
tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1))
tmp.replace(D / "manifest.json")
print(f"{n_alt} of {len(m['lines'])} lines heard differently by the second ASR")
