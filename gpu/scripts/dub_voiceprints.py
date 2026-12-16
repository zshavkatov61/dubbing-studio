"""Voice fingerprint (CAM++ embedding) of every line of an episode, on the Demucs voice stem: dub_episode_tts.py
groups a character's lines by them - a line whose own voice is far from its character's (a distorted roar, a line
the diarization gave the wrong label) is not used as that character's voice reference.
Usage: dub_voiceprints.py <set dir>   (env: envs/nemotron) -> <set>/voiceprints.json {line id: [192 floats]}
       dub_voiceprints.py <set dir> --spans <in.json {id: [start, end]}> <out.json>   (dub_line_cast.py: any stretches
       of 0.5 s and more, before there are lines)"""
import json
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

D = Path(sys.argv[1])
SPANS = sys.argv[3:5] if sys.argv[2:3] == ["--spans"] else None
if SPANS:
    spans, OUT, MIN_S = json.loads(Path(SPANS[0]).read_text()), Path(SPANS[1]), 0.5
else:
    spans = {x["id"]: (x["start"], x["end"]) for x in json.loads((D / "manifest.json").read_text())["lines"]}
    OUT, MIN_S = D / "voiceprints.json", 0.6
voc, sr = sf.read(str(D / "stems/vocals_16k.wav"), dtype="float32")
assert sr == 16000
ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
    model=str(Path.home() / "stt_bench/diar/models/campp.onnx"), num_threads=4))
out = {}
for i, (start, end) in spans.items():
    if end - start < MIN_S:                                        # too short for a stable fingerprint
        continue
    st = ex.create_stream()
    st.accept_waveform(sr, voc[int(start * sr):int(end * sr)])
    st.input_finished()
    e = np.array(ex.compute(st))
    out[i] = [round(float(v), 5) for v in e / np.linalg.norm(e)]
OUT.write_text(json.dumps(out))
print(f"{len(out)} of {len(spans)} lines fingerprinted")
