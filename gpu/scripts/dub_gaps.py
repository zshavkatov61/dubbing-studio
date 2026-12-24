"""Where the original voice stem is muted under the dub (dub_mix.py). numpy only."""
import re

import numpy as np

PAD = 0.12          # s around every word
TAIL = 0.35         # s at most the mute follows a voice that goes on past the word times
LEAD = 1.0          # ... and runs ahead of a word the voice is already saying: the ASR starts the first word of a
                    # sentence late (2026-12-24: "Nega" written at 367.29 s is spoken from 366.4 at -22 dB; the listener
                    # heard the original voice before every dubbed line of that scene)
DIP_DB = -45.0      # the voice stem below this: the voice has stopped
MIN_OPEN = 0.6      # s: a shorter gap between words stays muted (a scrap of a word or a breath, not laughter)
HOP = 0.01


def plausible_end(w):
    """A word end the ASR stretched over the music or silence after it is cut to a length the word can be said in:
    0.2 s a letter + 0.5 s, at least 1.5 s. 2026-12-11, an Uzbek show: "oʻp...." 43.5 s and "xohlaysan?." 32 s long
    made one-word lines of that length (voicing failed: the hearing check takes 30 s at most), "Ketdik.." 6.4 s.
    The mix must cut it too: 2026-12-23, "oʻrningdan..." 15.8 s long muted 14 s of a woman's sobs."""
    letters = len(re.sub(r"\W", "", w["word"]))
    return min(float(w["end"]), float(w["start"]) + max(1.5, 0.2 * letters + 0.5))


def mute_spans(words, voice, sr, stay=()):
    """words = [(start, end)] in seconds -> [[start, end]] to mute, sorted, not overlapping. voice = the original voice
    stem (mono). stay = stretches kept as they are (lines that are not voiced): a mute never grows into them."""
    spans = []
    for a, b in sorted((max(0.0, a - PAD), b + PAD) for a, b in words):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    h = int(HOP * sr)

    def sounds(t):
        """The voice is on in the 30 ms around t."""
        i = int(t * sr)
        seg = voice[max(0, i - h):i + 2 * h]
        return len(seg) > 0 and 10 * np.log10(float(np.mean(np.square(seg))) + 1e-12) > DIP_DB

    def free(t):
        return not any(a - PAD <= t <= b + PAD for a, b in stay)

    end = len(voice) / sr
    for s in spans:
        a, b = s
        while s[0] > max(0.0, a - LEAD) and sounds(s[0] - HOP) and free(s[0] - HOP):
            s[0] = max(0.0, s[0] - HOP)
        while s[1] < min(end, b + TAIL) and sounds(s[1] + HOP) and free(s[1] + HOP):
            s[1] += HOP
    out = []
    for a, b in spans:
        kept_between = out and any(out[-1][1] <= (x + y) / 2 <= a for x, y in stay)
        if out and a - out[-1][1] < MIN_OPEN and not kept_between:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
