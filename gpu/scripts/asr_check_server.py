"""Ovoz (Uzbek STT) as the hearing check of dub_episode_tts.py: Whisper does not know Uzbek well (2026-12-08, one
episode: Whisper CER median 0.25 and 27 of 38 good lines flagged as unclear; Ovoz 0.01 and 10 - the short shouts
that really were wrong). With a language code (ky, tg, tk) - GigaAM-Multilingual-v2: Whisper has no Kyrgyz and is
useless in Tajik and Turkmen (GigaAM's model card: WER 4-7 %). Runs in envs/hf5 (Ovoz) or envs/hf4
(GigaAM), started by dub_episode_tts.py as a child process:
one wav path (16 kHz) per stdin line -> one "@@" + JSON line {"text": ...} on stdout ("@@ready" once loaded; other
stdout lines are model chatter and are skipped by the reader)."""
import json
import sys

import torch
from transformers import AutoModel

LANG = sys.argv[1] if len(sys.argv) > 1 else "uz"
if LANG == "uz":
    model = AutoModel.from_pretrained("ali10x/ovoz-stt-v1-600m", trust_remote_code=True).cuda().eval()
else:
    model = AutoModel.from_pretrained("ai-sage/GigaAM-Multilingual-v2", revision="rnnt", trust_remote_code=True,
                                      language=LANG, device="cuda", fp16_encoder=True).eval()


def hear(path):
    if LANG == "uz":
        return model.transcribe(path, word_timestamps=False).text
    with torch.inference_mode():
        return model.transcribe(path, language=LANG)["e2e"].text


print("@@ready", flush=True)
for line in sys.stdin:
    path = line.strip()
    if not path:
        continue
    try:
        text = hear(path)
    except Exception as e:  # a broken take is "not heard", not a crash of the voicing step
        print(f"the hearing check failed on {path}: {e}", file=sys.stderr, flush=True)
        text = ""
    print("@@" + json.dumps({"text": text}, ensure_ascii=False), flush=True)
