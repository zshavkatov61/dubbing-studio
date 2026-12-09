"""Voice check for word -> speaker attribution: CAM++ voice fingerprints (embeddings) decide disputed words and phrases;
speaker voice profiles come from the diarization's own long turns. Model: diar/models/campp.onnx.

Where the fingerprints are computed -- env CAMPP_DEVICE:
  cpu-parallel (default, also "auto")  sherpa-onnx on CPU, CAMPP_WORKERS clips at a time (default 16)
  cpu    the original CPU version: sherpa-onnx, one clip at a time, CAMPP_THREADS threads (default 8)
  gpu    ONNX Runtime CUDA + kaldi-native-fbank (run in envs/campp_gpu)
All give identical transcripts (checked on the episode, 2026-11-30). Speaker attribution of the 51-min episode:
cpu-parallel 4-5 s, cpu 25-30 s, gpu ~20 s. The GPU loses here: every clip is short and has its own length, so it pays
a fixed set-up cost per clip, and clips cannot be batched (CAM++ averages over the whole clip, padding changes the
result). PyTorch on the GPU was no better (8.2 s vs 2.0 s per 300 clips). Every step collects its clips first and
computes them in one batch; results are cached per audio file, so a span is never embedded twice."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR = 16000
DEBUG = bool(os.environ.get("VOICE_DEBUG"))
MODEL = Path.home() / "stt_bench/diar/models/campp.onnx"
DEVICE = None                                      # which backend is in use, set on first use
_BACKEND = None                                    # (embed one clip -> raw vector, number of parallel workers)
_POOL = None


def _preload_cuda():
    """The CUDA / cuDNN libraries come from nvidia-* pip packages and are not on the loader path: load them once by
    full path (RTLD_GLOBAL) before the ONNX Runtime CUDA session is created."""
    import ctypes
    import glob
    import site
    libs = sorted({p for sp in site.getsitepackages() for p in glob.glob(f"{sp}/nvidia/**/lib/lib*.so*", recursive=True)})
    pending, loaded = libs, set()
    for _ in range(4):                               # a few passes: some libraries need others loaded first
        left = []
        for p in pending:
            try:
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                loaded.add(Path(p).name.split(".so")[0])
            except OSError:
                left.append(p)
        pending = left
    return {"libcudart", "libcublas", "libcudnn"} <= loaded


def _gpu_backend():
    """CAM++ on the GPU through ONNX Runtime. Features are made exactly as sherpa-onnx makes them (80 kaldi fbank bins,
    20 Hz - Nyquist-400, no dither, no edge snipping, samples in [-1, 1], per-clip mean removed: the model's
    'global-mean' setting). cuDNN algorithm search is off: every clip has a new length, and searching per length made
    the GPU 10x slower than the CPU."""
    import kaldi_native_fbank as knf
    import onnxruntime as ort
    if "CUDAExecutionProvider" not in ort.get_available_providers() or not _preload_cuda():
        raise RuntimeError("no CUDA ONNX Runtime")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(MODEL), so, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"})])
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider not active")
    o = knf.FbankOptions()
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = False
    o.frame_opts.samp_freq = SR
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20.0
    o.mel_opts.high_freq = -400.0

    def one(x):
        fb = knf.OnlineFbank(o)
        fb.accept_waveform(SR, x.tolist())
        fb.input_finished()
        n = fb.num_frames_ready
        if n == 0:
            return np.zeros(192, np.float32)
        f = np.stack([fb.get_frame(i) for i in range(n)]).astype(np.float32)
        f -= f.mean(0, keepdims=True)
        return sess.run(None, {"x": f[None]})[0][0]
    return one, int(os.environ.get("CAMPP_WORKERS", 8))


def _cpu_backend(parallel):
    import ctypes
    # sherpa-onnx's CUDA build (installed in envs/campp_gpu) links ALSA, absent on the server: a copy unpacked from the
    # Ubuntu package (no root). Harmless for the CPU build.
    alsa = Path.home() / "stt_bench/syslibs/root/usr/lib/x86_64-linux-gnu/libasound.so.2"
    if alsa.exists():
        ctypes.CDLL(str(alsa), mode=ctypes.RTLD_GLOBAL)
    import sherpa_onnx
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(MODEL), num_threads=1 if parallel else int(os.environ.get("CAMPP_THREADS", 8)), provider="cpu"))

    def one(x):
        st = ext.create_stream()
        st.accept_waveform(sample_rate=SR, waveform=np.ascontiguousarray(x, dtype=np.float32))
        st.input_finished()
        return np.asarray(ext.compute(st), dtype=np.float32)
    return one, int(os.environ.get("CAMPP_WORKERS", 16)) if parallel else 1


def _backend():
    global _BACKEND, DEVICE
    if _BACKEND is None:
        want = os.environ.get("CAMPP_DEVICE", "cpu-parallel")
        if want == "gpu":
            _BACKEND, DEVICE = _gpu_backend(), "gpu"
        if _BACKEND is None:
            par = want != "cpu"
            _BACKEND, DEVICE = _cpu_backend(par), "cpu-parallel" if par else "cpu"
    return _BACKEND


def embed_many(clips):
    """Normalised CAM++ embeddings of several audio clips, computed in parallel on the chosen device."""
    global _POOL
    one, workers = _backend()
    if workers > 1 and len(clips) > 1:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(workers)
        vs = list(_POOL.map(one, clips))
    else:
        vs = [one(c) for c in clips]
    out = np.stack(vs).astype(np.float32) if vs else np.zeros((0, 192), np.float32)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def embed(samples):
    return embed_many([samples])[0]


_CACHE, _CACHE_WAV = {}, None


def embed_spans(wav, spans):
    """spans: list of span tuples ((start_s, end_s), ...) -- one piece, or several pieces glued together (the
    single-speaker parts of a phrase). One batch for all spans not seen yet; cached per audio array."""
    global _CACHE, _CACHE_WAV
    if _CACHE_WAV is not wav:
        _CACHE, _CACHE_WAV = {}, wav
    keys = [tuple((int(a * SR), int(b * SR)) for a, b in sp) for sp in spans]
    todo = list(dict.fromkeys(k for k in keys if k not in _CACHE))
    if todo:
        clips = [wav[k[0][0]:k[0][1]] if len(k) == 1 else np.concatenate([wav[x:y] for x, y in k]) for k in todo]
        for k, v in zip(todo, embed_many(clips)):
            _CACHE[k] = v
    return [_CACHE[k] for k in keys]


def exclusive(turns, label, min_len):
    own = sorted((s, e) for s, e, k in turns if k == label)
    others = sorted((s, e) for s, e, k in turns if k != label)
    out = []
    for s, e in own:
        cur = [(s, e)]
        for os_, oe in others:
            if oe <= s or os_ >= e:
                continue
            nxt = []
            for a, b in cur:
                if oe <= a or os_ >= b:
                    nxt.append((a, b))
                else:
                    if os_ > a:
                        nxt.append((a, os_))
                    if oe < b:
                        nxt.append((oe, b))
            cur = nxt
        out += [(a, b) for a, b in cur if b - a >= min_len]
    return out


def profiles(wav, turns, min_len=1.5, max_pieces=20, max_piece=6.0):
    """Mean CAM++ embedding per speaker from its longest non-overlapped turns."""
    jobs = []
    for k in sorted({t[2] for t in turns}):
        pcs = sorted(exclusive(turns, k, min_len), key=lambda x: x[0] - x[1])[:max_pieces]
        if not pcs:
            pcs = sorted(exclusive(turns, k, 0.6), key=lambda x: x[0] - x[1])[:max_pieces]
        if pcs:
            jobs.append((k, [((a, min(b, a + max_piece)),) for a, b in pcs]))
    embs = embed_spans(wav, [sp for _, sps in jobs for sp in sps])
    prof, i = {}, 0
    for k, sps in jobs:
        m = np.mean(embs[i:i + len(sps)], 0)
        i += len(sps)
        prof[k] = m / (np.linalg.norm(m) + 1e-9)
    return prof


def _minus(a, b, cuts):
    """[a, b] minus the union of the intervals in cuts -> list of (start, end)."""
    out, cur = [], a
    for s, e in sorted(cuts):
        if s > cur:
            out.append((cur, min(s, b)))
        cur = max(cur, e)
        if cur >= b:
            break
    if cur < b:
        out.append((cur, b))
    return [(x, y) for x, y in out if y - x > 0.01]


def voice_check(aw, turns, wav, margin=0.10, min_sec=1.0, neighbour_only=True, prof=None, exclusive_only=True,
                short_sec=0.5, short_margin=0.15, nb_window=3.0, short_exclusive=True, short_grow=0.0, short_len=0.8):
    """aw: output of diar_common.attribute_words (modified in place). Returns number of phrases moved.
    Phrases of min_sec or more move at `margin`; short ones (a one-word reply like "Rahmat.", judged on at least
    `short_sec` s of audio, never running into the next word) need `short_margin`. The new speaker must talk in a
    phrase within `nb_window` s.
    short_grow > 0: a short reply's clip also takes up to `short_grow` s of the silence before it and grows to
    `short_len` s, never touching the neighbouring words (CTC word stamps, e.g. Ovoz, end at the last letter's spike,
    so "Rahmat." alone is ~0.3 s: too little audio for CAM++)."""
    from diar_common import phrases, word_core
    prof = prof if prof is not None else profiles(wav, turns)
    if len(prof) < 2:
        return 0
    names = list(prof)
    P = np.stack([prof[k] for k in names])
    phs = []
    for ph in phrases(aw):
        # a phrase may still hold two speakers (strong change inside); check each single-speaker part separately
        part = [ph[0]]
        for i in ph[1:]:
            if aw[i]["speaker"] == aw[part[-1]]["speaker"]:
                part.append(i)
            else:
                phs.append(part)
                part = [i]
        phs.append(part)
    plan = []                                         # clips are fixed before any decision: one batch
    for n, idx in enumerate(phs):
        a = float(aw[idx[0]]["start"])
        b = word_core(aw[idx[-1]])[1]
        spk = aw[idx[0]]["speaker"]
        if spk not in prof:
            continue
        need, lim = margin, min_sec
        if b - a < min_sec:
            if not short_sec:
                continue
            nxt = float(aw[idx[-1] + 1]["start"]) if idx[-1] + 1 < len(aw) else b + short_sec
            if short_grow:
                prv = float(aw[idx[0] - 1]["end"]) if idx[0] > 0 else 0.0
                a = max(a - short_grow, min(a, prv + 0.05))
                b = max(b, min(a + short_len, nxt - 0.05))
            else:
                b = max(b, min(a + short_sec, nxt))
            if b - a < 0.8 * short_sec:
                continue
            need, lim = short_margin, 0.8 * short_sec
        pieces = ((a, b),)
        if exclusive_only and (need == margin or short_exclusive):
            # overlapped stretches carry the other voice too (e.g. a phrase starting under the previous speaker's
            # padded turn): judge on the single-speaker audio, or not at all when too little of it is left
            ex = _minus(a, b, [(s, e) for s, e, k in turns if k != spk and s < b and e > a])
            ex_len = sum(y - x for x, y in ex)
            if ex_len >= lim:
                pieces = tuple(ex)
            elif ex_len < 0.7 * (b - a):
                continue
        plan.append((n, idx, a, b, spk, need, pieces))
    moved = 0
    for (n, idx, a, b, spk, need, _), e in zip(plan, embed_spans(wav, [p[-1] for p in plan])):
        sims = P @ e
        j = int(np.argmax(sims))
        best = names[j]
        if best == spk or sims[j] - sims[names.index(spk)] < need:
            continue
        if neighbour_only:
            nb = set()
            for m in range(n - 4, n + 5):
                if 0 <= m < len(phs) and m != n:
                    q = phs[m]
                    gap = (a - float(aw[q[-1]]["end"])) if m < n else (float(aw[q[0]]["start"]) - b)
                    if gap < nb_window:
                        nb.add(aw[q[0]]["speaker"])
            if best not in nb:
                continue
        for i in idx:
            aw[i]["speaker"] = best
        moved += 1
    return moved


def voice_relabel(aw, turns, wav, prof, margin=0.05, min_len=0.8, window=10.0, ex_min=0.5):
    """Last pass, fixes diarization errors (not just boundaries): every single-speaker phrase part of >= min_len s
    (short parts judged on 0.5 s from their start, never into the next word) moves to the closest speaker profile when
    that is closer than the current speaker by `margin` and the diarization has that speaker talking within `window`
    s. Judged on the single-speaker audio when >= ex_min s of it exists, else on the whole part (overlap-marked
    stretches are often one voice). Tuned on the dev conversations (2026-11-30). Returns number of parts moved."""
    from diar_common import phrases, word_core
    names = list(prof)
    if len(names) < 2:
        return 0
    P = np.stack([prof[k] for k in names])
    parts = []
    for ph in phrases(aw):
        part = [ph[0]]
        for i in ph[1:]:
            if aw[i]["speaker"] == aw[part[-1]]["speaker"]:
                part.append(i)
            else:
                parts.append(part)
                part = [i]
        parts.append(part)
    by_spk = {}
    for s, e, k in turns:
        by_spk.setdefault(k, []).append((s, e))
    plan = []
    for idx in parts:
        spk = aw[idx[0]]["speaker"]
        if spk not in prof:
            continue
        a, b = float(aw[idx[0]]["start"]), word_core(aw[idx[-1]])[1]
        nxt = float(aw[idx[-1] + 1]["start"]) if idx[-1] + 1 < len(aw) else b + 0.5
        b = max(b, min(a + 0.5, nxt))
        if b - a < min_len:
            continue
        ex = _minus(a, b, [(s, e) for s, e, k in turns if k != spk and s < b and e > a])
        ex_len = sum(y - x for x, y in ex)
        plan.append((idx, a, b, spk, tuple(ex) if ex_len >= ex_min else ((a, b),)))
    moved = 0
    for (idx, a, b, spk, _), e in zip(plan, embed_spans(wav, [p[-1] for p in plan])):
        sims = P @ e
        j = int(np.argmax(sims))
        best = names[j]
        if best == spk or sims[j] - sims[names.index(spk)] < margin:
            continue
        if not any(s - window <= b and e_ + window >= a for s, e_ in by_spk.get(best, [])):
            continue
        if DEBUG:
            print(f"  relabel {[aw[q]['word'] for q in idx]} {spk} -> {best} (+{sims[j] - sims[names.index(spk)]:.2f})")
        for q in idx:
            aw[q]["speaker"] = best
        moved += 1
    return moved


def make_decider(aw_ref, wav, prof, turns, margin=0.05, min_sec=0.6, window=5.0):
    """For diar_common.smooth_flips: a short speaker flip (e.g. a one-word reply like "rahmat.") is merged into its
    neighbour only if its own audio does not clearly sound like someone else. Candidates: the flip's speaker, the
    neighbour, and anyone the diarization has talking within `window` s. Returns the label to use."""
    from diar_common import word_core

    def decide(idx, cur, tgt):
        a, b = float(aw_ref[idx[0]]["start"]), word_core(aw_ref[idx[-1]])[1]
        if b - a < min_sec or tgt not in prof:
            return tgt
        cands = {cur, tgt} | {k for s, e, k in turns if s <= b + window and e >= a - window}
        cands = [k for k in cands if k in prof]
        e = embed_spans(wav, [((a, b),)])[0]
        sims = {k: float(prof[k] @ e) for k in cands}
        best = max(sims, key=sims.get)
        return best if best != tgt and sims[best] - sims[tgt] >= margin else tgt
    return decide


def resolve_ambiguous(aw, cands, wav, prof, ratio=0.5, min_seg=0.5, margin=0.05):
    """Words that two diarization turns cover almost equally (second speaker >= `ratio` of the first, e.g. a word
    straddling two sub-second turns): let the voice choose between those two speakers. Consecutive words with the
    same pair are judged together. Returns number of word groups changed."""
    from diar_common import phrases, word_core
    n, changed, i = len(aw), 0, 0
    ph_of = {q: m for m, ph in enumerate(phrases(aw)) for q in ph}

    def pair(j):
        c = cands[j]
        if len(c) >= 2 and c[1][1] >= ratio * c[0][1] and c[0][0] in prof and c[1][0] in prof:
            return frozenset((c[0][0], c[1][0]))
        return None

    groups = []                                       # a group only ever changes its own words: fix them first
    while i < n:
        p = pair(i)
        if p is None:
            i += 1
            continue
        j = i
        # never across a sentence end or a pause: "oʻxshamaydi. Koʻramiz." are two speakers' words
        while j + 1 < n and pair(j + 1) == p and aw[j + 1]["speaker"] == aw[i]["speaker"] and ph_of[j + 1] == ph_of[i]:
            j += 1
        a, b = float(aw[i]["start"]), word_core(aw[j])[1]
        if b - a >= min_seg:
            groups.append((i, j, p, a, b))
        i = j + 1
    for (i, j, p, a, b), e in zip(groups, embed_spans(wav, [((g[3], g[4]),) for g in groups])):
        sims = {k: float(prof[k] @ e) for k in p}
        best = max(sims, key=sims.get)
        other = next(k for k in p if k != best)
        if sims[best] - sims[other] >= margin and any(aw[q]["speaker"] != best for q in range(i, j + 1)):
            if DEBUG:
                print(f"  ambiguous {[(w['word'], w['speaker']) for w in aw[i:j + 1]]} -> {best} {sims}")
            for q in range(i, j + 1):
                aw[q]["speaker"] = best
            changed += 1
    return changed


MID_GAP = 0.1          # s between the two runs: no pause at all
MID_MAX_WORDS, MID_MAX_SEC = 6, 2.5


def resolve_split_phrases(aw, wav, prof, max_words=2, max_sec=0.8, min_sec=0.6, margin=0.05):
    """A pause-free phrase made of exactly two short runs ("Yeymiz,<A> yeymiz.<B>", "Vaalaykum<A> assalom.<B>") is
    one utterance cut by a turn edge; smoothing cannot pick a side (neither run is longer), so the voice of the whole
    phrase decides between the two speakers.
    A cut in the middle of a sentence with no pause at all ("Are you satisfied<A> now, Hunter Son?<B>", 2026-12-08:
    one character dubbed in two voices) is one speaker even with longer runs (up to MID_MAX_WORDS / MID_MAX_SEC each):
    the voice decides, and when it does not clearly prefer one side the sentence stays with whoever began it.
    Returns number of phrases changed."""
    from diar_common import SENT_END, phrases, word_core
    plan = []
    for ph in phrases(aw):
        runs = []
        for i in ph:
            if runs and runs[-1][0] == aw[i]["speaker"]:
                runs[-1][1].append(i)
            else:
                runs.append([aw[i]["speaker"], [i]])
        if len(runs) != 2 or any(s not in prof for s, _ in runs):
            continue
        w1, w2 = aw[runs[0][1][-1]], aw[runs[1][1][0]]
        mid = not w1["word"].rstrip().endswith(SENT_END) and float(w2["start"]) - float(w1["end"]) < MID_GAP
        mw, ms = (MID_MAX_WORDS, MID_MAX_SEC) if mid else (max_words, max_sec)
        if any(len(ix) > mw or sum(word_core(aw[q])[1] - word_core(aw[q])[0] for q in ix) >= ms for _, ix in runs):
            continue
        a, b = float(aw[ph[0]]["start"]), word_core(aw[ph[-1]])[1]
        if b - a >= min_sec:
            plan.append((ph, runs, a, b, mid))
    changed = 0
    for (ph, runs, a, b, mid), e in zip(plan, embed_spans(wav, [((p[2], p[3]),) for p in plan])):
        sims = {s: float(prof[s] @ e) for s, _ in runs}
        best = max(sims, key=sims.get)
        if mid and sims[best] - min(sims.values()) < margin:
            best = runs[0][0]                     # no clear voice preference: the sentence stays with its first speaker
        if mid or sims[best] - min(sims.values()) >= margin:
            if DEBUG:
                print(f"  split phrase {[(aw[q]['word'], aw[q]['speaker']) for q in ph]} -> {best} {sims}")
            for q in ph:
                aw[q]["speaker"] = best
            changed += 1
    return changed


def refine_boundaries(aw, wav, prof, max_shift=2, min_seg=0.5, margin=0.05, max_gap=1.0, punct_margin=0.15,
                      max_sentence=4, max_sentence_sec=3.0):
    """At every close speaker change A -> B, consider handing the last 1-2 words of A to B, or the first 1-2 words of
    B to A. Only the disputed words are judged: they move if their own voice is closer to the other speaker by
    `margin` (+ `punct_margin` when the change moves off a . ? ! -- the old boundary or one the moved words pass
    over, as in "ochib | ketdi. Yeymiz," -- into the middle of a sentence).
    Besides 1-2 words, the move may take a whole sentence (up to `max_sentence` words to the nearest . ? !), so a
    sentence like "Mendan nima istaysiz?" moves as one piece instead of being split "Mendan | nima istaysiz?".
    Among the moves that clear their need, the one with the largest margin over its need wins.
    Returns number of changes moved."""
    from diar_common import SENT_END, word_core

    def sent_end(k):
        return aw[k]["word"].rstrip().endswith(SENT_END)

    def candidates(i):
        """Possible moves at the change after word i: list of (idx, old, new, k, a, b), or None if no change."""
        A, B = aw[i]["speaker"], aw[i + 1]["speaker"]
        if A == B or A not in prof or B not in prof or float(aw[i + 1]["start"]) - float(aw[i]["end"]) >= max_gap:
            return None
        a0 = i
        while a0 - 1 >= 0 and aw[a0 - 1]["speaker"] == A:
            a0 -= 1
        b1 = i + 1
        while b1 + 1 < n and aw[b1 + 1]["speaker"] == B:
            b1 += 1
        ms_a, ms_b = set(range(1, max_shift + 1)), set(range(1, max_shift + 1))
        if max_sentence:
            ms_a |= {next((m for m in range(1, max_sentence + 1) if i - m >= a0 and sent_end(i - m)), 1)}
            ms_b |= {next((m for m in range(1, max_sentence + 1) if i + m < b1 and sent_end(i + m)), 1)}
        out = []
        for idx, old, new, k in ([(list(range(i - m + 1, i + 1)), A, B, i - m) for m in sorted(ms_a)] +
                                 [(list(range(i + 1, i + m + 1)), B, A, i + m) for m in sorted(ms_b)]):
            if idx[0] <= a0 - 1 or idx[0] < 0 or idx[-1] >= n or (old == A and idx[0] <= a0) \
                    or (old == B and idx[-1] >= b1):
                continue                          # each side keeps at least one word
            a, b = float(aw[idx[0]]["start"]), word_core(aw[idx[-1]])[1]
            if b - a < min_seg or (len(idx) > max_shift and b - a > max_sentence_sec):
                continue
            out.append((idx, old, new, k, a, b))
        return out

    n = len(aw)
    # prefetch: every candidate of the current labelling in one batch (moves later only add a few new spans)
    embed_spans(wav, [((c[4], c[5]),) for i in range(n - 1) for c in (candidates(i) or [])])
    moved, i = 0, 0
    while i < n - 1:
        cands = candidates(i)
        if cands is None:
            i += 1
            continue
        A, B = aw[i]["speaker"], aw[i + 1]["speaker"]
        best, log = None, []
        embs = embed_spans(wav, [((c[4], c[5]),) for c in cands])
        for (idx, old, new, k, a, b), e in zip(cands, embs):   # A's last m words -> B, B's first m words -> A
            gain = float(prof[new] @ e) - float(prof[old] @ e)
            passed = [i] + idx[:-1]           # word ends the change slides over (old boundary first)
            need = margin + (punct_margin if any(sent_end(q) for q in passed) and not sent_end(k) else 0.0)
            log.append(f"{[aw[q]['word'] for q in idx]}->{new} gain {gain:+.3f} need {need:.2f}")
            if gain >= need and (best is None or gain - need > best[0]):
                best = (gain - need, idx, new, k)
        if DEBUG and log:
            print(f"  change {A}->{B} after '{aw[i]['word']}' @{aw[i]['start']:.1f}: " + "; ".join(log)
                  + f"  -> moved={best is not None}")
        if best is not None:
            for q in best[1]:
                aw[q]["speaker"] = best[2]
            moved += 1
            i = max(i, best[3]) + 1
        else:
            i += 1
    return moved


def attribute_with_voice(turns, words, wav, prof=None, refine_margin=0.05, margin=0.05, punct_margin=0.15,
                         voice_smooth=True, ambiguous=True, split_phrases=True, sentence_moves=True,
                         exclusive_only=True, short_phrases=True, short_exclusive=True, refine=True,
                         smooth_margin=0.05, relabel=True, relabel_margin=0.05, relabel_len=0.8, relabel_window=10.0,
                         short_grow=0.2):
    """Full v2 pipeline with voice:
      1. coverage/depth assignment            (diar_common.attribute_words)
      2. ambiguous words -> voice decides between the two covering speakers
      3. phrase smoothing of 1-2-word flips, the voice can overrule a merge
      3b. two-run short phrases ("Yeymiz,<A> yeymiz.<B>") -> the voice picks one speaker
      4. boundary refinement on the disputed words (or a whole sentence)
      5. phrase voice check (on the single-speaker part of each phrase; short replies at a stricter margin)
      6. voice relabel of any phrase part >= 0.8 s to a speaker talking within 10 s
    Returns (words with speakers, stats)."""
    from diar_common import attribute_words, smooth_flips
    prof = prof if prof is not None else profiles(wav, turns)
    if len(prof) < 2:
        return attribute_words(turns, words), dict(boundaries_moved=0, phrases_moved=0, ambiguous_changed=0)
    cands = []
    aw = attribute_words(turns, words, smooth=False, cand_out=cands)
    na = resolve_ambiguous(aw, cands, wav, prof) if ambiguous else 0
    if voice_smooth:
        smooth_flips(aw, decide=make_decider(aw, wav, prof, turns, margin=smooth_margin))
    else:
        smooth_flips(aw)
    if split_phrases:
        resolve_split_phrases(aw, wav, prof)
    nb = refine_boundaries(aw, wav, prof, margin=refine_margin, punct_margin=punct_margin,
                           max_sentence=4 if sentence_moves else 0) if refine and refine_margin is not None else 0
    npm = voice_check(aw, turns, wav, margin=margin, prof=prof, exclusive_only=exclusive_only,
                      short_sec=0.5 if short_phrases else None, short_exclusive=short_exclusive,
                      short_grow=short_grow) \
        if margin is not None else 0
    nr = voice_relabel(aw, turns, wav, prof, margin=relabel_margin, min_len=relabel_len, window=relabel_window) \
        if relabel else 0
    return aw, dict(boundaries_moved=nb, phrases_moved=npm + nr, ambiguous_changed=na)
