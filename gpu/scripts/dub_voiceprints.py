"""Voice fingerprint (CAM++ embedding) of every line of an episode, on the Demucs voice stem: dub_episode_tts.py
groups a character's lines by them - a line whose own voice is far from its character's (a distorted roar, a line
the diarization gave the wrong label) is not used as that character's voice reference.
Usage: dub_voiceprints.py <set dir>   (env: envs/nemotron) -> <set>/voiceprints.json {line id: [192 floats]}"""
import json
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

D = Path(sys.argv[1])
m = json.loads((D / "manifest.json").read_text())
voc, sr = sf.read(str(D / "stems/vocals_16k.wav"), dtype="float32")
assert sr == 16000
ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
    model=str(Path.home() / "stt_bench/diar/models/campp.onnx"), num_threads=4))
out = {}
for x in m["lines"]:
    if x["end"] - x["start"] < 0.6:                                # too short for a stable fingerprint
        continue
    st = ex.create_stream()
    st.accept_waveform(sr, voc[int(x["start"] * sr):int(x["end"] * sr)])
    st.input_finished()
    e = np.array(ex.compute(st))
    out[x["id"]] = [round(float(v), 5) for v in e / np.linalg.norm(e)]
(D / "voiceprints.json").write_text(json.dumps(out))
print(f"{len(out)} of {len(m['lines'])} lines fingerprinted")
