"""The colour of a voice - how its sound is spread over the octaves - and a clip brought to another colour
(dub_episode_tts.py). numpy only.

2026-12-26, "Rangsiz gullar" listened to a third time: "when he or she speaks the tone of the voice changes sharply,
it becomes too thin". The pitch of the takes was right by then; their colour was not. A clone takes the colour of the
clip it is cloned from - the room, the microphone, what the separation left of the music - and one character was cloned
from many clips: of Barno's six samples one gave takes with 150-400 Hz 11 dB over 600-3400 Hz and another 0.8 dB, and
half of her lines were cloned from themselves. Line after line her voice went from full to thin and back (the kidnapped
woman's from 450 Hz of spectral centre to 1250 and back), where the hand-made dub keeps one colour: neighbouring lines of
one character differed by more than 6 dB in the lows in 22 % of the pairs, in the hand-made dub in 7 %; the one
character cloned from a single clip was as steady as the actors (2.4 dB against 3.0)."""
import numpy as np

BANDS = (120, 240, 480, 960, 1920, 3840, 7680)   # Hz: six octaves, the voice from its lowest note to its hiss
CENTRES = np.sqrt(np.array(BANDS[:-1], float) * np.array(BANDS[1:], float))
LOUD = 0.25         # of the loudest frame: quieter frames are pauses and breaths, they do not count


def colour(y, sr):
    """Level of each octave of BANDS in the spoken part of a clip, dB against their mean (None: under 0.3 s of sound
    or a sample rate that does not reach the top band)."""
    y = np.asarray(y, np.float32)
    n = 2048 if sr <= 24000 else 4096
    if sr < 2 * BANDS[-1] or len(y) < max(n, int(0.3 * sr)):
        return None
    frames = np.stack([y[k:k + n] for k in range(0, len(y) - n + 1, n // 2)])
    rms = np.sqrt((frames ** 2).mean(1))
    if float(rms.max()) < 1e-4:
        return None
    s = (np.abs(np.fft.rfft(frames[rms >= LOUD * rms.max()] * np.hanning(n), axis=1)) ** 2).sum(0)
    f = np.fft.rfftfreq(n, 1 / sr)
    lv = np.array([10 * np.log10(float(s[(f >= a) & (f < b)].sum()) + 1e-12) for a, b in zip(BANDS, BANDS[1:])])
    return lv - lv.mean()


def apart(a, b):
    """How far two colours are, dB (the mean over the octaves); None when one of them is not measured."""
    return None if a is None or b is None else float(np.abs(np.asarray(a) - np.asarray(b)).mean())


def recolour(y, sr, target, share=1.0, most=9.0):
    """The clip with its octaves brought towards `target` (a colour): `share` of the way, `most` dB an octave at most,
    the gain running smoothly from one octave to the next; no phase shift, the length kept. A clip that cannot be
    measured comes back as it is."""
    now = colour(y, sr)
    if now is None or target is None:
        return y
    gain = np.clip(share * (np.asarray(target, float) - now), -most, most)
    y = np.asarray(y, np.float32)
    spec = np.fft.rfft(y)
    f = np.maximum(np.fft.rfftfreq(len(y), 1 / sr), 1.0)
    spec *= 10 ** (np.interp(np.log2(f), np.log2(CENTRES), gain) / 20)
    out = np.fft.irfft(spec, len(y)).astype(np.float32)
    peak = float(np.abs(out).max())
    return out * (0.98 / peak) if peak > 0.98 else out
