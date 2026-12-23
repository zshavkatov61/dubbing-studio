"""The pitch of a voice, to catch a take that squeaks (dub_episode_tts.py). numpy + librosa.

2026-12-23, "Rangsiz gullar" (46 min): a line cloned from a cry sometimes comes out far above the actor's own pitch - a
whole sentence at 516 Hz where she says it at 231 ("Отпустите меня"), at 621 where she cries at 417. Whisper hears
every word, the voiceprint has nothing to compare with (all her lines are cries), so nothing stopped it; to the
listener the hero chirps. 26 of 530 lines were more than 1.25x above the original."""
import librosa
import numpy as np

SR = 16000
SQUEAK = 1.2        # a take this many times higher than the original line is voiced again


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


def too_high(take, original, usual=None):
    """How far a take is above what the line allows: 0 = fine, else the ratio beyond SQUEAK. original = the pitch of the
    original line; not measured (a whisper, a word of 0.3 s): usual, the character's median, with twice the room."""
    if not take or not (original or usual):
        return 0.0
    ratio = take / original / SQUEAK if original else take / usual / (1 + 2 * (SQUEAK - 1))
    return max(0.0, ratio - 1.0)
