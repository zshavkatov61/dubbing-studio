"""Shared text helpers for dubbing translation: language names, OmniVoice speaking rates, syllable counting, the
length range a translation must hit to fit the original slot, role names and scene-context formatting."""
import json
import re
from pathlib import Path

LANG = {"ru": "Russian", "en": "English", "tr": "Turkish", "kk": "Kazakh (Cyrillic script)", "ar": "Arabic (Modern Standard, Arabic script)",
        "zh": "Mandarin Chinese (simplified)", "es": "Spanish", "de": "German", "fr": "French", "hi": "Hindi (Devanagari script, not romanized)",
        "uz": "Uzbek (Latin script)", "tg": "Tajik (Cyrillic script)", "tk": "Turkmen (Latin script)",
        "ky": "Kyrgyz (Cyrillic script)"}
# source languages of the episode (speech recognition: uz -> Ovoz pipeline, the 6 UN languages -> multilingual STT)
SRC_LANG = {"uz": "Uzbek", "ru": "Russian", "en": "English", "zh": "Chinese", "ar": "Arabic", "fr": "French",
            "es": "Spanish"}
# how polite vs familiar address looks in the source language (kept in the translation prompt)
ADDRESS = {"uz": "Uzbek siz/sen", "ru": "Russian вы/ты", "fr": "French vous/tu", "es": "Spanish usted/tú",
           "ar": "Arabic forms of address", "zh": "Chinese 您/你", "en": "English forms of address and titles"}
# OmniVoice's own speaking rate, measured on round 1 (syllables per second; zh: characters per second)
# OmniVoice's own speaking rate, units (syllables; zh characters) per second. uz measured 2026-12-08 on 40 lines
# of three episodes with no duration given (median 6.6, p25-p75 6.2-7.1). tg / tk / ky measured 2026-12-22 on 11 lines
# of one slow speaker (4.7 / 4.9 / 4.9) and scaled by kk, which gave 4.9 there against its 5.6.
RATE = {"ru": 5.9, "en": 4.8, "tr": 5.8, "kk": 5.6, "zh": 5.3, "es": 7.4, "de": 6.1, "fr": 6.9, "uz": 6.6,
        "tg": 5.4, "tk": 5.6, "ky": 5.6}
VOWELS = {"ru": "аеёиоуыэюя", "kk": "аәеёиоөуұүыіэюя", "tr": "aeıioöuü", "es": "aeiouáéíóúü",
          "de": "aeiouäöüy", "tg": "аеёиоуэюяӣӯ", "tk": "aäeioöuüy", "ky": "аеёиоөуүыэюя",
          "fr": "aeiouyéèêàâîïôûù"}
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
    if lang == "uz":                     # every vowel is a syllable (maorif = ma-o-rif); Latin and Cyrillic script
        return len(re.findall(r"[aeiouаеёиоуэюяў]", t))
    if lang in VOWELS:
        return len(re.findall(f"[{VOWELS[lang]}]+", t))
    return None


# A word written long - "Нееееет!!", "Не-е-ет!", "Nooo" - is the word, said long. OmniVoice reads the letters: every
# "е" after a vowel begins with a "й". 2026-12-29, a line added in the editor: «Нееееет!!» was not heard as the word
# in any of 12 takes ("Не едет." / "Не едь." in 8 of them) and «Не-ет!» in 1 of 4; «Нет!» was "Нет." in 32 of 32.
# And the check, which counts letters, took "Не едет." for the closest to «Нееееет». So the voice gets the word as
# the dictionary spells it, and how long it is said is the line's time. A vowel three and more times in a row,
# hyphens between or not ("пожааалуйста", "Стоооой", "Что-о-о": said the same either way, 16 takes); two are words
# ("длиннее", "сообщение", "saat"), a consonant's three are too ("Schifffahrt"), and German writes even a vowel
# three times ("Seeelefant": two stay). "е", "ё", "ю", "я" also when doubled through a hyphen ("Не-ет"), which no
# compound word is.
_VOWEL = "".join(sorted(set("aeiouyаеёиоуыэюяў" + "".join(VOWELS.values()))))
_LONG = re.compile(rf"([{_VOWEL}])(?:-?\1){{2,}}|([еёюя])-\2", re.IGNORECASE)
_LONG_UZ = re.compile(r"([oO][ʻʼ‘’`'])[oO]{2,}")                 # "Yoʻoooq": the letter is oʻ
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_ROMAN = re.compile(r"[IVXLCDM]+")
_MARK = "\ue000"                                                  # stands for a letter taken out (long_vowels)


def _folded(text, lang=None, mark=""):
    keep = 2 if lang == "de" else 1

    def one(g):
        run = g.group(0).replace("-", "")
        kept = run[:keep] if g.group(1) else run[:1]
        return kept + mark * (len(run) - len(kept))

    def word(m):
        w = m.group(0)
        if _ROMAN.fullmatch(w) or len(set(w.lower()) - {"-"}) < 2:     # "VIII"; "ООО", "а-а-а": one letter is all of it
            return w
        return _LONG.sub(one, w)

    return _WORD.sub(word, _LONG_UZ.sub(lambda g: g.group(1) + mark * (len(g.group(0)) - len(g.group(1))), text))


def unstretched(text, lang=None):
    """The text with every word written long as the word itself: "Нееееет!!" -> "Нет!!"."""
    return _folded(text, lang)


def long_vowels(text, lang=None):
    """The vowels a text was written long with, for the voice to hold them (dub_pitch.held): [(word, of, where,
    letters)] - the word's number among the text's words and how many these are, "only" / "last" / "inside" by
    where the vowel stands among the vowels of its word, and how many letters over the word's own it had.
    "Мамааа, нееет!" -> [(0, 2, "last", 2), (1, 2, "only", 2)]."""
    tokens = [w for w in text.split() if re.search(r"\w", w)]
    out = []
    for n, token in enumerate(tokens):
        s = _folded(token, lang, _MARK)
        if _MARK not in s:
            continue
        groups = [m.span() for m in re.finditer(f"[{_VOWEL}]+", s.replace(_MARK, ""), re.IGNORECASE)]
        i = at = 0                                                     # at: letters of the word passed so far
        while i < len(s):
            if s[i] != _MARK:
                i, at = i + 1, at + 1
                continue
            j = i
            while j < len(s) and s[j] == _MARK:
                j += 1
            g = next((k for k, (a, b) in enumerate(groups) if a <= at - 1 < b or a <= at - 2 < b == at - 1), None)
            if g is not None:
                where = "only" if len(groups) == 1 else "last" if g == len(groups) - 1 else "inside"
                out.append((n, len(tokens), where, j - i))
            i = j
    return out


GENDER = re.compile(r"\ba (man|woman|boy|girl)\b")


def heard_gender(desc, speaker):
    """"man" / "woman" by the pitch of the voice when the cast names no gender, else None. speaker = the manifest's
    entry (median_f0_hz, gender_guess, speech_s). Only a hint: shouting men measure as women, so what the cast says is
    never overruled, and under 3 s of speech nothing is said."""
    guess = {"male": "man", "female": "woman"}.get((speaker or {}).get("gender_guess"))
    if GENDER.search(desc) or not guess or (speaker.get("speech_s") or 0) < 3:
        return None
    return guess


CYR_LAT = dict(zip("абвгдезийклмнопрстуфхцыэёўқғҳіңөүұә", "abvgdeziyklmnoprstufhsieeoqghinouua", strict=True)) | {
    "ж": "j", "ч": "ch", "ш": "sh", "щ": "sh", "ю": "yu", "я": "ya", "ь": "", "ъ": ""}


def same_name(src, tgt):
    """The translation is only the original written in the other alphabet ("Sinimedia." - "Синимедиа"): one or two
    words, 6 letters or more (a shorter match can be a word: "Stop!" - "Стоп!")."""
    from difflib import SequenceMatcher

    def latin(s):
        return re.sub(r"[^a-z]", "", "".join(CYR_LAT.get(c, c) for c in s.lower()))

    a, b = latin(src), latin(tgt)
    return (len(src.split()) <= 2 and min(len(a), len(b)) >= 6
            and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.85)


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


# Questions the ASR wrote without "?" ("Are you satisfied") are voiced flat: the TTS reads intonation from punctuation.
_EN_AUX = ("are|is|am|was|were|do|does|did|can|could|will|would|shall|should|have|has|had|may|might|must|"
           "isn't|aren't|wasn't|weren't|don't|doesn't|didn't|can't|couldn't|won't|wouldn't|shouldn't|haven't|hasn't")
_EN_PRON = "you|i|we|they|he|she|it|this|that|there|anyone|anybody|someone|everyone|your|my|our|their|his|her"
_EN_WH = "what|who|whom|whose|why|where|when|how|which"
_LEAD = r"^(?:(?:so|well|now|then|and|but|oh|hey|okay|ok|wait|sir|lord|master)[,!.]?\s+)*"
_QWORDS = {"ru": r"(?:^|\s)(?:что|кто|где|когда|почему|зачем|как|какой|какая|какое|какие|сколько|куда|откуда|разве|неужели)\b|\sли\b",
           "uz": r"(?:^|\s)(?:nima|nimaga|nega|qanday|qachon|kim|qayer|qayerda|qayerga|qancha|qaysi)\w*|\w+mi(?:kin)?\s*$"}


def is_question(text, lang):
    """The line asks something: it ends with "?", or (no closing "." / "!") its words make it a question; English
    "Are you / Do you ..." counts even with a closing "." (a common ASR slip)."""
    t = text.strip().lower()
    if t.endswith("?"):
        return True
    if lang == "en":
        t2 = re.sub(_LEAD, "", t)
        if re.match(rf"(?:{_EN_AUX})\s+(?:not\s+)?(?:{_EN_PRON})\b", t2) and not t.endswith("!"):
            return True
        if re.match(rf"(?:{_EN_WH})\b", t2) and not re.match(rf"(?:what|how)\s+(?:a|an|great|nice|beautiful)\b", t2):
            return not t.endswith((".", "!"))
        return False
    if lang in _QWORDS and not t.endswith((".", "!")):
        return bool(re.search(_QWORDS[lang], t))
    return False


def as_question(text):
    """The same line ending with "?" (a closing "." "," "…" goes, "!" becomes "?!")."""
    t = text.rstrip()
    if t.endswith("?") or t.endswith("?!"):
        return t
    if t.endswith("!"):
        return t[:-1].rstrip() + "?!"
    return re.sub(r"[.,…;:\s]+$", "", t) + "?"
