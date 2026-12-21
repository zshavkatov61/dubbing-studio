"""Split the episode into voice and background with Demucs (htdemucs_ft), at the original 44.1 kHz, in constant memory:
the track is read from disk, and only the ~8 s segments being worked on are in RAM and on the GPU, for any length.
Usage: dub_separate.py <input audio/video> <out dir>   (env: envs/dub)
Writes vocals_44k.wav (mono), background_44k.wav (stereo), vocals_16k.wav (mono), separate.json (timing; written last:
its presence means the step is done).

Until 2026-12-21 demucs.apply_model got the whole track: its copies of the four stems took ~16x the size of the track in
RAM (~20 GB per hour), and a 3 h 11 min video was killed by the kernel on the 48 GB host. stream_model / stream_bag
below do the same arithmetic (random shift, 25 % overlapping segments, triangular weights, the bag's weights) but
write every sample out as soon as no later segment can change it."""
import json
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SR = 44100
OVERLAP = 0.25
MAX_SHIFT = SR // 2                    # demucs: shifts=1 moves the track by a random 0..0.5 s before cutting it
WAV_LIMIT = 2**32 - 4096               # a WAV file's sizes are 32-bit: past this its header would be wrong
BLOCK = 30 * SR                        # samples per read in the plain file passes


class RawTrack:
    """Interleaved stereo float32 file; read(start, n) gives (2, n): (samples - mean) / std inside the track, zeros
    outside it (demucs pads the normalized track, so the padding must not go through mean / std)."""

    mean, std = np.float32(0), np.float32(1)

    def __init__(self, path):
        self.f = open(path, "rb")
        self.n = Path(path).stat().st_size // 8

    def read(self, start, n):
        out = np.zeros((2, n), np.float32)
        a, b = max(0, start), min(self.n, start + n)
        if b > a:
            self.f.seek(a * 8)
            x = np.frombuffer(self.f.read((b - a) * 8), np.float32).reshape(-1, 2).T
            out[:, a - start:b - start] = (x - self.mean) / self.std
        return out

    def blocks(self):
        for a in range(0, self.n, BLOCK):
            yield self.read(a, min(BLOCK, self.n - a))


def level(track):
    """Mean and standard deviation (n - 1) of the track's mono sum, as demucs normalizes it."""
    mean = sum(float(x.mean(0).sum(dtype=np.float64)) for x in track.blocks()) / track.n
    dev = sum(float(np.square(x.mean(0) - mean, dtype=np.float64).sum()) for x in track.blocks())
    return np.float32(mean), np.float32((dev / max(1, track.n - 1)) ** 0.5)


def stream_model(run, read, n, seg, shift):
    """demucs.apply_model(shifts=1, split=True) for one model, piece by piece: yields (sources, 2, m) arrays that
    follow each other and cover the n samples exactly. run((2, seg)) -> (sources, 2, seg); read(start, m) -> (2, m)."""
    stride = int((1 - OVERLAP) * seg)
    weight = np.concatenate([np.arange(1, seg // 2 + 1), np.arange(seg - seg // 2, 0, -1)]).astype(np.float32)
    weight /= weight.max()
    total = n + MAX_SHIFT - shift      # the shifted track: MAX_SHIFT - shift samples of silence, then the track
    skip = to_drop = MAX_SHIFT - shift
    acc, acc_w = None, np.zeros(seg, np.float32)
    for off in range(0, total, stride):
        size = min(seg, total - off)
        left = (seg - size) // 2       # the last, short segment sits in the middle of the model's window
        y = run(read(off - left - skip, seg))[..., left:left + size]
        if acc is None:
            acc = np.zeros((y.shape[0], 2, seg), np.float32)
        acc[..., :size] += weight[:size] * y
        acc_w[:size] += weight[:size]
        ready = min(stride, total - off)
        piece = acc[..., :ready] / acc_w[:ready]
        for a in (acc, acc_w):         # what later segments still add to moves to the front
            a[..., :seg - stride] = a[..., stride:].copy()
            a[..., seg - stride:] = 0
        drop = min(to_drop, ready)
        to_drop -= drop
        if ready > drop:
            yield piece[..., drop:]


def stream_bag(runs, weights, read, n, seg, shifts):
    """A bag of models (demucs BagOfModels): each model's stems times its weights, added up; yields as stream_model.
    The models are shifted differently, so their pieces are cut to the same length first."""
    totals = np.sum(np.asarray(weights, np.float32), axis=0)
    streams = [stream_model(run, read, n, seg, s) for run, s in zip(runs, shifts)]
    pend = [None] * len(streams)
    done = 0
    while done < n:
        for i, p in enumerate(pend):
            if p is None or not p.shape[-1]:
                pend[i] = next(streams[i])
        m = min(p.shape[-1] for p in pend)
        out = 0.0
        for p, w in zip(pend, weights):
            out = out + p[..., :m] * np.asarray(w, np.float32)[:, None, None]
        yield out / totals[:, None, None]
        pend = [p[..., m:] for p in pend]
        done += m


def main(src, out):
    import soundfile as sf
    import torch
    from demucs.pretrained import get_model

    out.mkdir(parents=True, exist_ok=True)
    ff = str(Path.home() / "stt_bench/bin/ffmpeg")
    tmp = out / "mix_44k.f32.tmp"
    try:
        subprocess.run([ff, "-y", "-v", "error", "-i", str(src), "-f", "f32le", "-ac", "2", "-ar", str(SR), str(tmp)],
                       check=True)
        track = RawTrack(tmp)
        if track.n * 8 > WAV_LIMIT:
            sys.exit(f"the audio is {track.n / SR / 3600:.2f} h: background_44k.wav would pass the 4 GB limit of WAV "
                     f"files (max {WAV_LIMIT / 8 / SR / 3600:.2f} h) - set DUBBING_MAX_HOURS below that")
        t0 = time.perf_counter()
        bag = get_model("htdemucs_ft").cuda().eval()
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        track.mean, track.std = level(track)

        def runner(model):
            def run(x):
                with torch.no_grad():
                    return model(torch.from_numpy(x)[None].cuda())[0].cpu().numpy()
            return run

        seg = int(bag.models[0].segment * SR)
        shifts = [random.randint(0, MAX_SHIFT) for _ in bag.models]
        names = bag.sources                                                   # drums, bass, other, vocals
        v = names.index("vocals")
        with (sf.SoundFile(out / "vocals_44k.wav", "w", SR, 1, "FLOAT") as f_voc,
              sf.SoundFile(out / "background_44k.wav", "w", SR, 2, "FLOAT") as f_bg):
            for stems in stream_bag([runner(m) for m in bag.models], bag.weights, track.read, track.n, seg, shifts):
                stems = stems * track.std + track.mean
                f_voc.write(stems[v].mean(0))
                f_bg.write(sum(stems[i] for i in range(len(names)) if i != v).T)
        sep_s = time.perf_counter() - t0
    finally:
        tmp.unlink(missing_ok=True)
    p = subprocess.Popen([ff, "-v", "error", "-i", str(out / "vocals_44k.wav"), "-ar", "16000", "-f", "f32le", "-"],
                         stdout=subprocess.PIPE)
    with sf.SoundFile(out / "vocals_16k.wav", "w", 16000, 1, "FLOAT") as f16:
        while data := p.stdout.read(4 * BLOCK):
            f16.write(np.frombuffer(data, np.float32))
    if p.wait():
        sys.exit(f"ffmpeg could not resample the voice stem (exit code {p.returncode})")
    info = dict(model="htdemucs_ft", source=str(src), seconds=track.n / SR, load_s=round(load_s, 1),
                separate_s=round(sep_s, 1), gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2**20),
                ram_peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    (out / "separate.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
