"""Ovoz (Uzbek STT) as the hearing check of dub_episode_tts.py: Whisper does not know Uzbek well (2026-12-08, one
episode: Whisper CER median 0.25 and 27 of 38 good lines flagged as unclear; Ovoz 0.01 and 10 - the short shouts
that really were wrong). Runs in envs/hf5 (Ovoz's own packages), started by dub_episode_tts.py as a child process:
one wav path (16 kHz) per stdin line -> one "@@" + JSON line {"text": ...} on stdout ("@@ready" once loaded; other
stdout lines are model chatter and are skipped by the reader)."""
import json
import sys

from transformers import AutoModel

model = AutoModel.from_pretrained("ali10x/ovoz-stt-v1-600m", trust_remote_code=True).cuda().eval()
print("@@ready", flush=True)
for line in sys.stdin:
    path = line.strip()
    if not path:
        continue
    try:
        text = model.transcribe(path, word_timestamps=False).text
    except Exception as e:  # a broken take is "not heard", not a crash of the voicing step
        print(f"ovoz failed on {path}: {e}", file=sys.stderr, flush=True)
        text = ""
    print("@@" + json.dumps({"text": text}, ensure_ascii=False), flush=True)
