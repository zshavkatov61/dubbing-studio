"""Offline diarizers with simple APIs: senko, sherpa-onnx (3 embedding models), diarizen, 3dspeaker.
Each runs in its own venv: python diar_misc.py <system> [options]."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diar_common import BENCH, Timer, gpu_peak_mb, item_args, reset_gpu_peak, resolve_items, write_results  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("system", choices=["senko", "sherpa", "diarizen", "3dspeaker"])
ap.add_argument("--embedding", default="campp", help="sherpa: campp | titanet | wespeaker_r34")
ap.add_argument("--threshold", type=float, default=0.5, help="sherpa clustering threshold")
ap.add_argument("--suffix", default="", help="appended to the result folder name")
ap.add_argument("--repo", default="BUT-FIT/diarizen-wavlm-large-s80-md-v2", help="diarizen model")
ap.add_argument("--overlap", action="store_true", help="3dspeaker: pyannote overlap detection (gated seg-3.0)")
ap.add_argument("--seg-dur", type=float, default=None, help="3dspeaker: speech piece length for fingerprints (default 1.5 s, step = half)")
item_args(ap)
args = ap.parse_args()
items = resolve_items(args)
M = BENCH / "diar" / "models"


def run(name, load_fn, infer_fn, meta):
    with Timer() as tl:
        obj = load_fn()
    infer_fn(obj, items[0], warm=True)
    for item in items:
        reset_gpu_peak()
        with Timer() as tp:
            turns = infer_fn(obj, item)
        write_results(item, "offline", name, turns, dict(meta, load_seconds=round(tl.dt, 1),
                                                         processing_seconds=round(tp.dt, 2), gpu_peak_mb=gpu_peak_mb()))


if args.system == "senko":
    import senko

    def infer(d, item, warm=False):
        r = d.diarize(str(item / "audio_16k.wav"), generate_colors=False)
        segs = r["merged_segments"] if isinstance(r, dict) else r
        return [(s["start"], s["end"], s["speaker"]) for s in segs]
    run("senko", lambda: senko.Diarizer(device="cuda", warmup=True, quiet=True), infer,
        dict(model="senko (pyannote-seg VAD + CAM++ + clustering)", framework=f"senko {getattr(senko, '__version__', '')}",
             mode="offline", overlap="no", max_speakers="unlimited", license="MIT"))

elif args.system == "sherpa":
    import sherpa_onnx
    import soundfile as sf

    def load():
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(M / "sherpa-onnx-pyannote-segmentation-3-0/model.onnx")), num_threads=8),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(M / f"{args.embedding}.onnx"), num_threads=8),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=args.threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        assert cfg.validate(), "bad sherpa config"
        return sherpa_onnx.OfflineSpeakerDiarization(cfg)

    def infer(sd, item, warm=False):
        a = sf.read(str(item / "audio_16k.wav"), dtype="float32")[0]
        if warm:
            a = a[:16000 * 20]
        return [(r.start, r.end, r.speaker) for r in sd.process(a).sort_by_start_time()]
    run(f"sherpa-onnx__seg3.0+{args.embedding}{args.suffix}", load, infer,
        dict(model=f"sherpa-onnx: pyannote-seg-3.0 ONNX + {args.embedding} ONNX + fast clustering (thr {args.threshold})",
             framework=f"sherpa-onnx {sherpa_onnx.__version__} (CPU, 8 threads)", mode="offline", overlap="no",
             max_speakers="unlimited", license="Apache-2.0 (models: see their cards)"))

elif args.system == "diarizen":
    from diarizen.pipelines.inference import DiariZenPipeline

    def infer(p, item, warm=False):
        ann = p(str(item / "audio_16k.wav"), sess_name="audio")
        return [(t.start, t.end, k) for t, _, k in ann.itertracks(yield_label=True)]
    run(args.repo.replace("/", "__"), lambda: DiariZenPipeline.from_pretrained(args.repo), infer,
        dict(model=args.repo, framework="DiariZen (WavLM EEND + VBx)", mode="offline", overlap="yes",
             max_speakers="unlimited (4 overlapping locally)", license="weights CC-BY-NC-4.0 (non-commercial)"))

elif args.system == "3dspeaker":
    sys.path.insert(0, str(BENCH / "diar/repos/3D-Speaker"))
    from speakerlab.bin.infer_diarization import Diarization3Dspeaker
    import os

    MANY_VOICES = 0.25  # mean cosine of all speech pieces below which the audio is not one voice

    def load():
        # the models' ModelScope cache: with it 3D-Speaker loads them from disk; without it every run asks
        # modelscope.cn for the file list, and the step failed when the site timed out (2026-12-10)
        kw = dict(device="cuda", include_overlap=args.overlap,
                  model_cache_dir=str(Path.home() / ".cache/modelscope/hub/models"))
        if args.overlap:
            kw["hf_access_token"] = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
        p = Diarization3Dspeaker(**kw)
        if args.seg_dur:
            p.chunk = lambda st, ed, D=args.seg_dur: Diarization3Dspeaker.chunk(p, st, ed, dur=D, step=D / 2)
        p.cluster.cluster.__class__ = many_voices_spectral(type(p.cluster.cluster))
        return p

    def many_voices_spectral(base):
        """3D-Speaker counts speakers by the largest gap between the eigenvalues, the first one (always 0)
        included. On a long show with many voices the graph of pieces is loosely tied, that first gap wins, and
        the whole cast became one speaker (Million jamoasi, 28 min, 7+ voices, 2026-12-12). A single voice is
        told by the pieces' mean cosine: 0.32-0.50 on 14 single-speaker cuts of our jobs (TV drama, anime),
        0.14-0.21 on whole multi-speaker episodes. Below MANY_VOICES the count starts at two, as in SpeechBrain;
        clusters of one voice are still joined after it (merge_by_cos 0.8)."""
        from sklearn.metrics.pairwise import cosine_similarity

        class ManyVoices(base):
            def __call__(self, X, **kw):
                self.min_num_spks = 2 if float(cosine_similarity(X, X).mean()) < MANY_VOICES else 1
                return super().__call__(X, **kw)
        return ManyVoices

    def infer(p, item, warm=False):
        return [(float(s), float(e), str(k)) for s, e, k in p(str(item / "audio_16k.wav"))]
    run("3D-Speaker__campp" + ("+overlap" if args.overlap else "") + (f"__seg{args.seg_dur:g}s" if args.seg_dur else ""), load, infer,
        dict(model="3D-Speaker CAM++ diarization" + (" + pyannote overlap detection" if args.overlap else ""),
             framework="speakerlab (modelscope 3D-Speaker)", mode="offline", overlap="yes" if args.overlap else "no",
             max_speakers="unlimited", license="Apache-2.0"))
