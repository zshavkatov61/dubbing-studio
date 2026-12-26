"""The pitch of a voice: what a take should have, and a take moved to it; and a voice heard through a phone
(dub_episode_tts.py). numpy + librosa; repitch() needs praat-parselmouth, on_phone() scipy (envs/omnivoice).

2026-12-23, "Rangsiz gullar" (46 min): a line cloned from a cry sometimes comes out far above the actor's own pitch - a
whole sentence at 516 Hz where she says it at 231 ("Отпустите меня"), at 621 where she cries at 417. Whisper hears
every word, the voiceprint has nothing to compare with (all her lines are cries), so nothing stopped it; to the
listener the hero chirps. 26 of 530 lines were more than 1.25x above the original."""
import librosa
import numpy as np

SR = 16000
OFF = 1.15          # a take further than this from the pitch its line asks for is brought back inside it ...
INSIDE = 0.8        # ... to this much of the tolerance (in octaves), not to the pitch itself: the smallest move ...
SHIFT = 1.3         # ... and by this much at most: beyond it the timbre goes, another take is tried first
FOLLOW = 0.5        # of a line's rise or fall against its character's speaking pitch (in octaves) is asked of the take
CEIL = 1.35         # above this many times the character's speaking pitch a synthetic voice chirps, also where the
SPEAKS = {"man": 150.0, "woman": 250.0}  # actor cries at twice that; a speaking pitch is not above these, Hz


def voice_pitch(y, sr):
    """Median pitch of the voiced 10 ms frames, Hz (None: under 0.08 s of clear voice)."""
    y = np.asarray(y, np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    n, hop = 1024, 160
    if len(y) < n or float(np.abs(y).max()) < 1e-4:
        return None
    f0 = librosa.yin(y, fmin=65, fmax=900, sr=SR, frame_length=n, hop_length=hop, center=False)
    fr = librosa.util.frame(y, frame_length=n, hop_length=hop)[:, :len(f0)]
    rms = np.sqrt((fr ** 2).mean(0))
    lag = np.clip(np.round(SR / f0).astype(int), 1, n // 2)
    same = np.array([a[:-k] @ a[k:] / (np.sqrt((a[:-k] @ a[:-k]) * (a[k:] @ a[k:])) + 1e-9) for a, k in zip(fr.T, lag)])
    voiced = (same > 0.8) & (rms > 0.1 * rms.max())        # periodic, and not a breath or the echo of the background
    return float(np.median(f0[voiced])) if voiced.sum() >= 8 else None


def wanted(original, usual, gender=None):
    """The pitch a take should have: the original line's, kept between 0.75 and CEIL of the character's speaking pitch
    (usual: the median of his lines; of one who only cries it is not above SPEAKS). 2026-12-24, the same episode listened
    to again: every third take was more than 15 % below its line and the next one was not, so one woman spoke at 290 Hz
    and at 185 in the same scene; cries cloned at 500-590 Hz chirped next to her other lines at 220-280."""
    if not usual:
        return original
    base = min(usual, SPEAKS[gender]) if gender in SPEAKS else usual
    return float(min(max(original or usual, 0.75 * base), CEIL * base))


def aimed(original, usual, gender=None):
    """The pitch a take is asked to have: FOLLOW of the way from the character's speaking pitch to where the actor
    says the line (wanted). 2026-12-26, the episode listened to a third time ("the tone changes sharply, it becomes too
    thin"): asked for the actor's own pitch within 12 %, every second take had to be moved, a third of them by more
    than 20 % - a calm clone raised by a quarter is thin. Cloned from one sample a character's takes are 0.07-0.18
    octaves apart by themselves (the actor's lines 0.12-0.31); asked for half of the actor's rise within 15 %, with
    the sample tuned to the speaking pitch (dub_episode_tts.py), 65 of 564 takes are moved by more than 12 % (196
    before) and 29 by more than 20 % (112)."""
    if not usual:
        return original
    base = wanted(None, usual, gender)
    return float(base * (wanted(original, usual, gender) / base) ** FOLLOW)


def step_to(hz, target, tol=OFF, most=SHIFT):
    """How many times to move a take at `hz` for the pitch `target`: 1.0 within the tolerance, else the smallest move
    that brings it INSIDE of the tolerance, `most` at most."""
    r = target / hz
    if 1 / tol <= r <= tol:
        return 1.0
    inside = tol ** INSIDE
    return float(min(most, max(1 / most, r / inside if r > 1 else r * inside)))


JUMP = 1.35         # one half of a take this many times the other, beyond what the original line does: another voice


def halves(y, sr):
    """(pitch of the first half, of the second), None: under 1.2 s or one of them not measured."""
    if len(y) < 1.2 * sr:
        return None
    a, b = voice_pitch(y[: len(y) // 2], sr), voice_pitch(y[len(y) // 2:], sr)
    return (a, b) if a and b else None


def jump(take, original=None):
    """Octaves by which a take's rise or fall from its first half to its second goes beyond JUMP - or beyond what the
    original line does in the same direction (a question rises): 0 = fine. A steady take is always fine, whatever the
    original does. 2026-12-24: a question began at 264 Hz and ended at 171 where the actress stays at 240."""
    if not take:
        return 0.0
    mine = float(np.log2(take[0] / take[1]))
    theirs = float(np.log2(original[0] / original[1])) if original else 0.0
    allowed = max(float(np.log2(JUMP)), abs(theirs) if mine * theirs > 0 else 0.0)
    return max(0.0, abs(mine) - allowed)


def repitch(y, sr, ratio, lo=None, hi=None):
    """The take at `ratio` times its pitch, the timbre (formants) and the length kept: PSOLA (Praat). With lo / hi (Hz)
    the voice is also held between them all along: where its level (the median of 0.24 s) leaves them, that stretch is
    brought back, the melody inside it kept. 2026-12-24: a take began at 430 Hz and went on at 260 - "thin at first,
    as if not her voice, then clear"; its median was right. 11 % of the takes began more than a quarter above their
    own level, 5 % of the original lines."""
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(np.asarray(y, np.float64), sr)
    man = call(snd, "To Manipulation", 0.01, 65, 800)
    tier = call(man, "Extract pitch tier")
    n = int(call(tier, "Get number of points"))
    if lo is None or hi is None or n < 5:
        call(tier, "Multiply frequencies", snd.xmin, snd.xmax, float(ratio))
    else:
        t = np.array([call(tier, "Get time from index", k) for k in range(1, n + 1)])
        f = np.array([call(tier, "Get value at index", k) for k in range(1, n + 1)]) * float(ratio)
        level = np.array([np.median(f[np.abs(t - x) <= 0.12]) for x in t])
        scale = np.clip(level, lo, hi) / level
        scale = np.array([scale[np.abs(t - x) <= 0.05].mean() for x in t])   # no step where a stretch is brought back
        f *= np.clip(scale, 1 / 1.5, 1.5)
        tier = call("Create PitchTier", "level", snd.xmin, snd.xmax)
        for x, v in zip(t, f):
            call(tier, "Add point", float(x), float(v))
    call([tier, man], "Replace pitch tier")
    return call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32)


def quarters(y, sr):
    """Pitch of each quarter of a stretch of voice, Hz (None where it is not measured); []: under 1.2 s."""
    if len(y) < 1.2 * sr:
        return []
    k = len(y) // 4
    return [voice_pitch(y[i * k:(i + 1) * k], sr) for i in range(4)]


THIN_DB = -15.0     # the voice's 150-400 Hz this far under its 600-3400 Hz: the lows are cut (full voices -8..+9 dB,
                    # the far side of a phone call -20..-45)
THIN_HZ = 360.0     # ... which a line shows only below this pitch: a higher voice has nothing down there anyway
THIN_S = 30.0       # s: a line that cannot show it goes with the character's lines this close before and after


def lows_db(y, sr):
    """Level of 150-400 Hz against 600-3400 Hz in a stretch of voice, dB (None: under 0.13 s)."""
    n = 2048
    y = np.asarray(y, np.float32)
    if len(y) < n:
        return None
    w = np.hanning(n)
    s = sum(np.abs(np.fft.rfft(y[k:k + n] * w)) ** 2 for k in range(0, len(y) - n + 1, n // 2))
    f = np.fft.rfftfreq(n, 1 / sr)
    lo, mid = float(s[(f >= 150) & (f < 400)].sum()), float(s[(f >= 600) & (f < 3400)].sum())
    return float(10 * np.log10((lo + 1e-12) / (mid + 1e-12)))


def thin_lines(rows):
    """Lines the programme plays through a phone, a radio, a loudspeaker: the voice has no lows.
    rows = [(id, character, start s, lows_db, pitch Hz)] -> {id}. 2026-12-24, "Rangsiz gullar": the far side of four
    calls, 60 lines, nothing under 500 Hz (the hand-made dub cuts its voices the same way); cloned from such lines the
    voice came out thin in one line and full in the next - "a ridiculous voice at first, then a normal one"."""
    told = {i: db < THIN_DB for i, _, _, db, hz in rows if db is not None and hz and hz < THIN_HZ}
    out = {i for i, thin in told.items() if thin}
    for i, c, t, _, _ in rows:
        if i not in told:
            mine = [(u, j) for j, k, u, _, _ in rows if k == c and j in told and abs(u - t) <= THIN_S]
            sides = [min((x for x in mine if x[0] < t), key=lambda x: t - x[0], default=None),
                     min((x for x in mine if x[0] > t), key=lambda x: x[0] - t, default=None)]
            near = [told[x[1]] for x in sides if x]
            if near and all(near):
                out.add(i)
    return out


def on_phone(y, sr):
    """A take as the far side of a call sounds in the programme: 550-5500 Hz, 24 dB an octave outside."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(2, [550, min(5500, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, np.asarray(y, np.float64)).astype(np.float32)
