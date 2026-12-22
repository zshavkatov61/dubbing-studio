"""Russian word stress for the voice. OmniVoice guesses the stress of a bare word and sometimes misses ("в коротко'м
мире", 2026-12-22), and Whisper cannot hear it: the words are right. It does follow the acute accent (U+0301): the word
marked коро'тком came out right in 3 takes of 3, marked ко'ротком - wrong as asked. So every word is marked:
  - from the dictionary (data/ru_stress.tsv.gz, OpenRussian; corrections in data/ru_stress_extra.txt);
  - a form with several readings (стра'ны / страны') - GLM names the grammatical form that fits the sentence. GLM does
    not place the marks itself: asked to, it wrote ко'ротком, пе'чали, тру'дом;
  - a word that is in neither (names, loanwords), or a reading GLM did not choose, stays bare: as before.
A failure never stops the job: without GLM's answer only the dictionary's unambiguous words are marked.
Usage: dub_stress.py <set dir> --translations translate_<tag>_log.json  -> <set>/stress_ru.json
{line id: {"text": the translation, "say": the same with marks}}; dub_episode_tts.py voices "say" while "text" is
still the line's translation."""
import argparse
import gzip
import json
import re
from functools import cache
from pathlib import Path

ACUTE = "\u0301"
VOWELS = "аеёиоуыэюя"
DATA = Path(__file__).parent / "data"
WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.I)


# "в году', в лесу', в связи'": the place form after в / на is stressed on the ending, unlike the tables' го'ду, ле'су
PLACE = re.compile(r"\b(?:во?|на)\s+(?:[а-яё]+\s+){0,2}?(году|лесу|полу|углу|саду|мосту|снегу|берегу|краю|бою|ходу|"
                   r"раю|аду|носу|льду|шкафу|порту|строю|плену|долгу|мозгу|кругу|посту|балу|пруду|веку|виду)\b"
                   r"|\b(?:во?|на)\s+(связи|крови|тени|груди|ночи|степи|пыли|тиши|глуши|печи|цепи)\b", re.I)


@cache
def table():
    """form (е for ё) -> [(index of the stressed letter, it is ё, description)]"""
    out = {}
    with gzip.open(DATA / "ru_stress.tsv.gz", "rt", encoding="utf-8") as f:
        for row in f:
            form, readings = row.rstrip("\n").split("\t")
            out[form] = []
            for r in readings.split("|"):
                where, _, what = r.partition(":")
                out[form].append((int(where.rstrip("ё")), where.endswith("ё"), what))
    for row in (DATA / "ru_stress_extra.txt").read_text(encoding="utf-8").splitlines():
        for w in [] if row.startswith("#") else row.split():
            out[w.replace("'", "")] = [(w.index("'") - 1, False, "")]
    return out


def readings(word):
    """What the dictionary knows of a word that needs a mark; [] - nothing to mark (one vowel, ё) or unknown."""
    w = word.lower()
    if sum(c in VOWELS for c in w) < 2 or "ё" in w:
        return []
    return table().get(w, [])


def spots(text):
    """[(start, word, readings)] of the words to mark; a hyphenated word not in the dictionary goes part by part."""
    out = []
    place = {m.start(m.lastindex) for m in PLACE.finditer(text)}
    for m in WORD.finditer(text.replace(ACUTE, " ")):
        parts = [(m.start(), m.group())]
        if "-" in m.group() and not readings(m.group()):
            parts = [(m.start() + p.start(), p.group()) for p in re.finditer(r"[^-]+", m.group())]
        out += [(a, w, [(len(w) - 1, False, "")] if a in place else r) for a, w in parts if (r := readings(w))]
    return out


def mark(text, chosen=None):
    """The text with stress marks. chosen: {start of a word: number of its reading} for words with several."""
    if ACUTE in text:                                          # marked by hand already
        return text
    for a, w, rs in reversed(spots(text)):
        n = 0 if len(rs) == 1 else (chosen or {}).get(a)
        if n is None:
            continue
        i, yo, _ = rs[n]
        i += a
        text = text[:i] + (("Ё" if text[i].isupper() else "ё") if yo else text[i] + ACUTE) + text[i + 1:]
    return text


PROMPT = """In each numbered Russian sentence one word stands in «guillemets with a star» like «слова*».
Its stress depends on which word or grammatical form it is. Choose the option that fits the sentence.
Answer with JSON only, the number and the letter for every sentence: {"1": "A", "2": "B"}

"""


def show(w, r):
    return w[:r[0]] + ("ё" if r[1] else w[r[0]] + ACUTE) + w[r[0] + 1:]


def question(n, text, a, w, rs):
    opts = "\n".join(f"   {'ABCDEFGH'[k]}: {show(w.lower(), r)} = {r[2]}" for k, r in enumerate(rs))
    return f"{n}. {text[:a]}«{w}*»{text[a + len(w):]}\n{opts}"


def choose(texts, client, batch=20, workers=4):
    """{line id: {start: reading}} for the words with several readings, by GLM. Every word is asked twice, the options
    in the opposite order the second time; only a reading named both times counts (one pass: 5 wrong of 68)."""
    from concurrent.futures import ThreadPoolExecutor

    asks = [(i, t, *s) for i, t in texts.items() for s in ([] if ACUTE in t else spots(t)) if len(s[2]) > 1]

    def ask(job):
        group, step = job
        body = "\n".join(question(n, t, a, w, rs[::step]) for n, (_, t, a, w, rs) in enumerate(group, 1))
        try:
            r = client.chat([{"role": "user", "content": PROMPT + body}], max_tokens=300 + 30 * len(group),
                            reasoning_effort="low")
            got = dict(re.findall(r'"(\d+)"\s*:\s*"([A-H])', r["choices"][0]["message"]["content"]))
        except Exception as e:                                 # the words of this group stay unmarked
            print(f"  stress: no answer for {len(group)} words ({type(e).__name__}: {e})", flush=True)
            got = {}
        out = {}
        for n, (i, _, a, _, rs) in enumerate(group, 1):
            k = "ABCDEFGH".find(got.get(str(n), "?"))
            if 0 <= k < len(rs):
                out[i, a] = k if step == 1 else len(rs) - 1 - k
        return out

    groups = [asks[k:k + batch] for k in range(0, len(asks), batch)]
    votes = {1: {}, -1: {}}
    jobs = [(g, step) for g in groups for step in votes]
    with ThreadPoolExecutor(workers) as ex:
        for (_, step), got in zip(jobs, ex.map(ask, jobs), strict=True):
            votes[step].update(got)
    out = {}
    for (i, a), k in votes[1].items():
        if votes[-1].get((i, a)) == k:
            out.setdefault(i, {})[a] = k
    return out, len(asks)


def main():
    from glm_client import GLM

    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--translations", required=True)
    ap.add_argument("--model", default="GLM-5.3-Flash-NVFP4")
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="the dictionary only: homographs stay unmarked")
    args = ap.parse_args()
    texts = {r["id"]: r["text"] for r in json.loads(Path(args.translations).read_text())["results"]
             if r["lang"] == "ru" and r.get("text")}
    asks = sum(len(s[2]) > 1 for t in texts.values() for s in spots(t))
    chosen = {}
    if asks and not args.no_llm:
        try:
            client = GLM(args.model, 4, -(-asks // 20) * 2, approved=args.approved, min_interval=0.5, temperature=0.0)
            chosen, _ = choose(texts, client)
        except (Exception, SystemExit) as e:
            print(f"  stress: GLM is not available ({type(e).__name__}: {e}), dictionary only", flush=True)
    out = {i: {"text": t, "say": mark(t, chosen.get(i))} for i, t in texts.items()}
    many = [w for t in texts.values() for w in WORD.findall(t) if sum(c in VOWELS for c in w.lower()) > 1]
    bare = sorted({w.lower() for w in many if "ё" not in w.lower() and not spots(w)})
    (Path(args.set_dir) / "stress_ru.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"stress: {len(many)} words of two syllables or more, {sum(v['say'].count(ACUTE) for v in out.values())} marked, "
          f"{sum(map(len, chosen.values()))} of {asks} chosen by meaning, {len(bare)} unknown: {', '.join(bare[:40])}")


if __name__ == "__main__":
    main()
