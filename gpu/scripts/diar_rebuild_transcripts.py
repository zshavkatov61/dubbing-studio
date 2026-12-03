"""Rebuild speaker_transcript.txt (+ speaker_words.json) of existing diarization results with the v2 word -> speaker
attribution (diar_common.attribute_words); with --voice also the CAM++ voice steps (voice_check.attribute_with_voice:
boundary refinement + phrase check).
The previous transcript is kept as speaker_transcript_v1.txt for the folders named in --keep-old.
Usage: diar_rebuild_transcripts.py [--items ...] [--voice] [--keep-old offline/3D-Speaker__campp ...]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diar_common import (attribute_words, clean_words, diar_items, format_lines, lines_from_words, read_rttm,  # noqa: E402
                         results_dir)

ap = argparse.ArgumentParser()
ap.add_argument("--items", nargs="*", default=None)
ap.add_argument("--voice", action="store_true")
ap.add_argument("--refine-margin", type=float, default=0.05)
ap.add_argument("--punct-margin", type=float, default=0.15)
ap.add_argument("--phrase-margin", type=float, default=0.05)
ap.add_argument("--keep-old", nargs="*", default=[])
ap.add_argument("--only", nargs="*", default=None, help="kind/name result folders to rebuild (default: all)")
ap.add_argument("--words", default="words.json", help="ASR word file in the item folder, e.g. words_ovoz.json")
ap.add_argument("--suffix", default="", help="output name suffix, e.g. _ovoz -> speaker_transcript_ovoz.txt")
ap.add_argument("--keep-fillers", action="store_true", help="keep non-word sounds (h, m, mh, mhm, y) in the transcript")
ap.add_argument("--voice-kw", default="{}", help='extra voice_check.attribute_with_voice settings as JSON, '
                'e.g. {"voice_smooth": false} for Ovoz words')
args = ap.parse_args()

for item in ([Path(p) for p in args.items] if args.items else diar_items("real")):
    if not (item / args.words).exists():
        continue
    words = clean_words(json.loads((item / args.words).read_text()), drop_fillers=not args.keep_fillers)
    wav = None
    if args.voice:
        import soundfile as sf
        from voice_check import attribute_with_voice
        wav, _ = sf.read(str(item / "audio_16k.wav"), dtype="float32")
    for rttm in sorted(results_dir(item).glob("*/*/diarization.rttm")):
        d = rttm.parent
        key = f"{d.parent.name}/{d.name}"
        if args.only is not None and key not in args.only:
            continue
        turns = read_rttm(rttm)
        if wav is not None:
            aw, st = attribute_with_voice(turns, words, wav, refine_margin=args.refine_margin,
                                          margin=args.phrase_margin, punct_margin=args.punct_margin,
                                          **json.loads(args.voice_kw))
        else:
            aw, st = attribute_words(turns, words), {}
        old = d / f"speaker_transcript{args.suffix}.txt"
        if not args.suffix and key in args.keep_old and old.exists() and not (d / "speaker_transcript_v1.txt").exists():
            old.rename(d / "speaker_transcript_v1.txt")
        new = format_lines(lines_from_words(aw))
        before = old.read_text(encoding="utf-8") if old.exists() else ""
        old.write_text(new, encoding="utf-8")
        (d / f"speaker_words{args.suffix}.json").write_text(json.dumps(aw, ensure_ascii=False), encoding="utf-8")
        m = json.loads((d / "metrics.json").read_text())
        m[f"word_attribution{args.suffix}"] = f"words: {args.words}; v2: word core + coverage + depth tie-break + phrase smoothing" + (
            f" + voice steps (2026-11-30 v3: per-speaker coverage, sentence-aware refinement margin {args.refine_margin} / "
            f"after . ? ! {args.punct_margin}, split-phrase and short-reply checks, single-speaker phrase check margin "
            f"{args.phrase_margin}; settings {args.voice_kw}); boundaries moved {st['boundaries_moved']}, phrases moved "
            f"{st['phrases_moved']}" if wav is not None else "")
        (d / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
        print(f"{item.parent.name}/{key}: lines {before.count(chr(10))} -> {new.count(chr(10))}"
              + (f", {st}" if wav is not None else ""), flush=True)
