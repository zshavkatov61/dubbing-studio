"""Shared text helpers for dubbing translation: language names, OmniVoice speaking rates, syllable counting, the
length range a translation must hit to fit the original slot, role names and scene-context formatting."""
import json
import re
from pathlib import Path

LANG = {"ru": "Russian", "en": "English", "tr": "Turkish", "kk": "Kazakh (Cyrillic script)", "ar": "Arabic (Modern Standard, Arabic script)",
        "zh": "Mandarin Chinese (simplified)", "es": "Spanish", "de": "German", "fr": "French", "hi": "Hindi (Devanagari script, not romanized)",
        "uz": "Uzbek (Latin script)"}
# source languages of the episode (speech recognition: uz -> Ovoz pipeline, the 6 UN languages -> multilingual STT)
SRC_LANG = {"uz": "Uzbek", "ru": "Russian", "en": "English", "zh": "Chinese", "ar": "Arabic", "fr": "French",
            "es": "Spanish"}
# how polite vs familiar address looks in the source language (kept in the translation prompt)
ADDRESS = {"uz": "Uzbek siz/sen", "ru": "Russian вы/ты", "fr": "French vous/tu", "es": "Spanish usted/tú",
           "ar": "Arabic forms of address", "zh": "Chinese 您/你", "en": "English forms of address and titles"}
# OmniVoice's own speaking rate, measured on round 1 (syllables per second; zh: characters per second)
RATE = {"ru": 5.9, "en": 4.8, "tr": 5.8, "kk": 5.6, "zh": 5.3, "es": 7.4, "de": 6.1, "fr": 6.9}
VOWELS = {"ru": "аеёиоуыэюя", "kk": "аәеёиоөуұүыіэюя", "tr": "aeıioöuü", "es": "aeiouáéíóúü",
          "de": "aeiouäöüy", "fr": "aeiouyéèêàâîïôûù"}
ROLE_EN = {"SPK_00": "TV programme host (voice-over)", "SPK_02": "Shahlo, the main heroine, a woman",
           "SPK_03": "Shahlo's ex-husband, father of Sarvar and Sitora, a man",
           "SPK_04": "Azamat, a man, Shahlo's admirer", "SPK_05": "Sitora, Shahlo's teenage daughter",
           "SPK_07": "Azamat's wife", "SPK_10": "Shahlo's elderly mother", "SPK_11": "Sitora's husband, a man"}


def units(text, lang):
    t = text.lower()
    if lang == "zh":
        return len(re.findall(r"[一-鿿]", t))
    if lang == "en":
        n = 0
        for w in re.findall(r"[a-z']+", t):
            k = len(re.findall(r"[aeiouy]+", w))
            n += max(1, k - (1 if k > 1 and w.endswith("e") and not w.endswith("le") else 0))
        return n
    if lang in VOWELS:
        return len(re.findall(f"[{VOWELS[lang]}]+", t))
    return None


def target_range(lang, dur):
    if lang not in RATE:
        return None
    c = RATE[lang] * dur
    return max(1, round(0.85 * c)), max(2, round(1.10 * c))


def ctx_lines(ctx):
    out = []
    for part in re.split(r"\s(?=\d\d:)", ctx.strip()):
        mm = re.match(r"(\d\d):(.*)", part)
        if mm:
            out.append(f"- {ROLE_EN.get('SPK_' + mm.group(1), 'SPK_' + mm.group(1))}: {mm.group(2).strip()}")
        elif part:
            out.append(f"- (same speaker as the line): {part}")
    return "\n".join(out) or "- (none)"


def mmss(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def episode_script(path, lines, roles=None):
    """Whole episode as '[mm:ss] role: text' turns (new turn on speaker change or a pause > 2 s); the words of each
    line to translate form their own turn marked [Lxx]. roles: speaker label -> description (default ROLE_EN)."""
    roles = ROLE_EN if roles is None else roles
    words = sorted(json.loads(Path(path).read_text()), key=lambda w: w["start"])
    by_spk = {}
    for x in lines:
        by_spk.setdefault(x["speaker"], []).append(x)
    for w in words:
        w["line"] = next((x["id"] for x in by_spk.get(w["speaker"], []) if w["start"] >= x["start"] - 0.05
                          and w["end"] <= x["end"] + 0.05), None)
    turns, cur = [], None
    for w in words:
        if (cur is None or w["speaker"] != cur["speaker"] or w["line"] != cur["line"]
                or w["start"] - cur["end"] > 2.0):
            cur = dict(speaker=w["speaker"], line=w["line"], start=w["start"], end=w["end"], words=[])
            turns.append(cur)
        cur["words"].append(w["word"])
        cur["end"] = w["end"]
    out = []
    for t in turns:
        mark = f"[{t['line']}] " if t["line"] else ""
        out.append(f"{mmss(t['start'])} {mark}{roles.get(t['speaker'], t['speaker'])}: {' '.join(t['words'])}")
    return "\n".join(out)


def src_text(x):
    """Source-language text of a line (text_src; older Uzbek manifests have text_uz)."""
    return x.get("text_src") or x.get("text_uz", "")
