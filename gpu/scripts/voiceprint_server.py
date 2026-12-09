"""CAM++ voice fingerprints for dub_episode_tts.py's voice-consistency pass, as a child process in envs/nemotron
(sherpa-onnx lives there): one wav path per stdin line -> one "@@" + JSON line [192 floats] on stdout ("@@ready"
once loaded; "@@null" if the file could not be read)."""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import sherpa_onnx

ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
    model=str(Path.home() / "stt_bench/diar/models/campp.onnx"), num_threads=4))
print("@@ready", flush=True)
for line in sys.stdin:
    path = line.strip()
    if not path:
        continue
    try:
        y, _ = librosa.load(path, sr=16000)
        st = ex.create_stream()
        st.accept_waveform(16000, y)
        st.input_finished()
        e = np.array(ex.compute(st))
        print("@@" + json.dumps([round(float(v), 5) for v in e / np.linalg.norm(e)]), flush=True)
    except Exception as err:  # a broken take: not measured
        print(f"voiceprint failed on {path}: {err}", file=sys.stderr, flush=True)
        print("@@null", flush=True)
