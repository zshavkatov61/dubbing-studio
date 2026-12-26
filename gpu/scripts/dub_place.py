"""How a voiced line sits in the mix: the same steps for the whole episode (dub_mix.py) and for one line the studio's
editor has just voiced again (dub_editor.py), so what the editor plays is what the video will have.
numpy + soxr; ffmpeg from ~/stt_bench/bin for the speed-up."""
import subprocess
from pathlib import Path

import numpy as np
import soxr

FF = str(Path.home() / "stt_bench/bin/ffmpeg")
MAX_SPEED = 1.15     # a take longer than its window is sped up by this much at most, the pitch kept
OVERRUN = 0.3        # s a line may run into the next one rather than lose its last word
PEAKS = 50           # a second: the outline of a clip the editor draws


def speed_up(y, rate, sr):
    """Faster at the same pitch, by ffmpeg's atempo (it overlaps whole pieces of the waveform). librosa's
    time_stretch is a phase vocoder: it smears a voice into a metallic echo even at x1.05 (2026-12-22)."""
    raw = subprocess.run([FF, "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
                          "-af", f"atempo={rate:.5f}", "-f", "f32le", "-"],
                         input=y.astype(np.float32).tobytes(), check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def trim_edges(y, sr, thr=10 ** (-50 / 20), keep=0.02):
    """Drop silence at both ends (below -50 dBFS, 20 ms kept): the dub starts when the line starts and does not
    spend its window on padding. Soft onsets are far above -50 dB, so no sound is cut."""
    loud = np.flatnonzero(np.abs(y) > thr)
    if not len(loud):
        return y
    k = int(keep * sr)
    return y[max(0, loud[0] - k):min(len(y), loud[-1] + 1 + k)]


def window_end(x, lines):
    """Until when line x may sound, s: its own end, or just before the next line starts (a silenced line does not
    count: there is nothing to run into). `at` / `until`: where the dub sits (dub_edits.apply)."""
    nxt = min((y["at"] for y in lines if y["at"] > x["at"] + 0.05 and y.get("mode") != "mute"), default=x["until"] + 10)
    return max(x["until"], nxt - 0.05)


def rms(y):
    return float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0


def place(y, sr_y, sr, window_s, loud, extra_db=0.0, max_speed=MAX_SPEED, overrun=OVERRUN):
    """A take as it goes into the mix -> (clip at `sr`, what was done to it).
    Resampled; the silence at its ends dropped; longer than its window (s) it is sped up a little, may run `overrun`
    into the next line and only beyond that is cut; as loud as `loud` (the RMS of the original voice of that line,
    +-12 dB) plus `extra_db` set by hand; a 10 ms fade-in."""
    y = soxr.resample(y, sr_y, sr, quality="VHQ").astype(np.float32)  # resample_poly's short filter left a mirror
    y = trim_edges(y, sr)                                 # image of the voice's top at 12.5-14 kHz (2026-12-22)
    note = dict(speed=1.0, cut_s=0.0, gain_db=None)
    win = int(window_s * sr)
    if len(y) > win * 1.02:
        note["speed"] = round(min(max_speed, len(y) / win), 4)
        y = speed_up(y, min(max_speed, len(y) / win), sr)
    limit = win + int(overrun * sr)                      # rather run a little into the next line than lose a word
    if len(y) > limit:
        note["cut_s"] = round((len(y) - limit) / sr, 2)
        y = y[:limit]
        f = min(len(y), int(0.08 * sr))
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    r_y = rms(y)
    if loud > 1e-4 and r_y > 1e-4:
        note["gain_db"] = round(float(np.clip(20 * np.log10(loud / r_y), -12, 12)), 1)
        y *= 10 ** (note["gain_db"] / 20)
    if extra_db:
        y *= 10 ** (float(np.clip(extra_db, -24, 24)) / 20)
    f = min(len(y), int(0.01 * sr))
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
    return y, note


def outline(y, sr, per_s=PEAKS):
    """The clip's loudest sample in every 1/per_s s, 0-255 (the editor draws the clip with it)."""
    n = max(1, int(sr / per_s))
    k = len(y) // n
    if k == 0:
        return [int(min(255, 255 * float(np.abs(y).max()) ** 0.5))] if len(y) else []
    top = np.abs(y[:k * n]).reshape(k, n).max(1)
    return [int(v) for v in np.minimum(255, 255 * np.sqrt(top))]
