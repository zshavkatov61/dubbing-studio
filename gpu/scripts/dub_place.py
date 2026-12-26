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


JOIN = 0.008         # s: the ramp where a piece of a take is silenced, and the overlap where two pieces are joined
SPEEDS = (0.6, 1.6)  # the tempo a person may give a take


def spans(pairs, total):
    """[[a, b]] in seconds, each within 0..total, sorted and merged."""
    out = []
    for a, b in sorted((max(0.0, float(a)), min(total, float(b))) for a, b in pairs or []):
        if b - a <= 0:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def shaped(y, sr, shape):
    """A take with what a person did to its sound in the studio's editor (dub_edits.py, a line's `audio`): pieces
    silenced (`mutes`), pieces taken out (`cuts`), its start and its end cut (`head`, `tail`). Seconds of the take as
    it is given here - at its own speed, the silence at its ends already dropped. Pieces are joined over 8 ms, so a
    cut does not click. A take with nearly everything cut (under 0.1 s left) is left whole: None is returned."""
    total, ramp = len(y) / sr, max(1, int(JOIN * sr))
    y = y.copy()
    for a, b in spans(shape.get("mutes"), total):
        i, j = int(a * sr), int(b * sr)
        r = min(ramp, (j - i) // 2)
        y[i:i + r] *= np.linspace(1, 0, r, dtype=np.float32)
        y[i + r:j - r] = 0
        y[j - r:j] *= np.linspace(0, 1, r, dtype=np.float32)
    ends = [[0, shape.get("head") or 0], [total - (shape.get("tail") or 0), total]]
    gone = spans([*ends, *(shape.get("cuts") or [])], total)
    kept, t = [], 0.0
    for a, b in gone:
        if a - t > 0.001:
            kept.append((t, a))
        t = b
    if total - t > 0.001:
        kept.append((t, total))
    if sum(b - a for a, b in kept) < 0.1:
        return None
    out = y[int(kept[0][0] * sr):int(kept[0][1] * sr)]
    for a, b in kept[1:]:
        nxt = y[int(a * sr):int(b * sr)]
        r = min(ramp, len(out), len(nxt))
        down, up = np.linspace(1, 0, r, dtype=np.float32), np.linspace(0, 1, r, dtype=np.float32)
        out = np.concatenate([out[:len(out) - r], out[len(out) - r:] * down + nxt[:r] * up, nxt[r:]])
    return out.astype(np.float32)


def place(y, sr_y, sr, window_s, loud, extra_db=0.0, max_speed=MAX_SPEED, overrun=OVERRUN, shape=None):
    """A take as it goes into the mix -> (clip at `sr`, what was done to it).
    Resampled; the silence at its ends dropped; then what a person did to its sound (`shape`, see shaped(): cut at
    the start or the end, pieces taken out or silenced, a tempo, fades); longer than its window (s) it is sped up a
    little - unless the person set its tempo - may run `overrun` into the next line and only beyond that is cut; as
    loud as `loud` (the RMS of the original voice of that line, +-12 dB) plus `extra_db` set by hand; a 10 ms
    fade-in. The note says what was done and, when the clip is not simply the take, the take's own length and
    outline (`take`): the editor draws what was cut on it."""
    shape = shape or {}
    y = soxr.resample(y, sr_y, sr, quality="VHQ").astype(np.float32)  # resample_poly's short filter left a mirror
    y = trim_edges(y, sr)                                 # image of the voice's top at 12.5-14 kHz (2026-12-22)
    note = dict(speed=1.0, cut_s=0.0, gain_db=None)
    whole = y
    if any(shape.get(k) for k in ("head", "tail", "cuts", "mutes")):
        cut = shaped(y, sr, shape)
        if cut is None:
            note["edit_ignored"] = True                   # nothing would be left of the take
        else:
            y = cut
    win = int(window_s * sr)
    tempo = float(shape.get("speed") or 0)
    if tempo and abs(tempo - 1) > 0.005:                  # the person's tempo: slower or faster, and no other
        tempo = float(np.clip(tempo, *SPEEDS))
        note["speed"] = round(tempo, 4)
        y = speed_up(y, tempo, sr)
    elif len(y) > win * 1.02:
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
    f = min(len(y), int(max(0.01, float(shape.get("fade_in") or 0)) * sr))
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
    f = min(len(y), int(float(shape.get("fade_out") or 0) * sr))
    if f:
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    if len(whole) != len(y) or note["speed"] != 1.0:      # the clip is not simply the take: the take, for the editor
        note["take"] = dict(dur=round(len(whole) / sr, 3), peaks=outline(whole, sr))
    return y, note


def outline(y, sr, per_s=PEAKS):
    """The clip's loudest sample in every 1/per_s s, 0-255 (the editor draws the clip with it)."""
    n = max(1, int(sr / per_s))
    k = len(y) // n
    if k == 0:
        return [int(min(255, 255 * float(np.abs(y).max()) ** 0.5))] if len(y) else []
    top = np.abs(y[:k * n]).reshape(k, n).max(1)
    return [int(v) for v in np.minimum(255, 255 * np.sqrt(top))]
