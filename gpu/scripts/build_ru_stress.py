"""Builds data/ru_stress.tsv.gz (word form -> stressed vowel) for dub_stress.py from the OpenRussian tables
(https://github.com/Badestrand/russian-dictionary: nouns / verbs / adjectives / others .csv, CC BY-SA 4.0).
A row: form <TAB> readings joined by "|"; a reading is "<index of the stressed letter>[ё][:<what the form is>]" - the
description only where the form has several readings (стра'ны / страны'), for choosing by meaning.
Usage: build_ru_stress.py <folder with the csv files>"""
import csv
import gzip
import re
import sys
from pathlib import Path

VOWELS = "аеёиоуыэюя"
NAMES = {"sg": "singular", "pl": "plural", "nom": "nominative", "gen": "genitive", "dat": "dative", "acc": "accusative",
         "inst": "instrumental", "prep": "prepositional", "m": "masculine", "f": "feminine", "n": "neuter",
         "decl": "", "past": "past tense", "presfut": "present/future (a statement or question)", "imperative": "imperative (a command or request)", "sg1": "I", "sg2": "ты", "sg3": "he/she",
         "pl1": "we", "pl2": "вы", "pl3": "they", "short": "short form", "accented": "dictionary form"}
SKIP = {"bare", "translations_en", "translations_de", "gender", "partner", "animate", "indeclinable", "sg_only",
        "pl_only", "aspect"}


def reading(form):
    """'коро'тком' -> ('коротком', 3, False); None: no usable stress mark."""
    f = form.strip(" *()/").lower().replace("\u0301", "'")
    if not re.fullmatch(r"[а-яё'-]+", f):
        return None
    bare = f.replace("'", "")
    if sum(c in VOWELS for c in bare) < 2:
        return None
    if "ё" in bare:
        return bare.replace("ё", "е"), bare.index("ё"), True
    marks = [i for i, c in enumerate(f) if c == "'"]
    if len(marks) != 1 or marks[0] == 0 or bare[marks[0] - 1] not in VOWELS:
        return None
    return bare, marks[0] - 1, False


def derived(name, row):
    """Forms the tables leave out but their columns settle: потеря'л -> потеря'в(ши), задыха'лся -> задыха'вшись,
    ды'шат + дышу' -> дыша', точна' -> точне'е, краси'ва -> краси'вее."""
    cell = {k: re.split(r"[,;/ ]+", v)[0].strip("*()") for k, v in row.items() if isinstance(v, str)}
    if name == "verbs":
        past, they, i = cell["past_m"], cell["presfut_pl3"], cell["presfut_sg1"]
        if cell["aspect"] == "perfective":
            if past.endswith(("л", "л'")):
                yield from (past[:-1] + "в", past[:-1] + "вши")
            elif past.endswith("лся"):
                yield past[:-3] + "вшись"
        elif cell["aspect"] == "imperfective" and (m := re.fullmatch(r"(.+?)[юяуа]('?)т(ся)?", they)):
            stem, end, tail = m[1], m[2], "сь" if m[3] else ""
            vowel = "а" if re.search(r"[жшчщ]$", stem) else "я"
            if end or re.search(r"[ую]'(сь)?$", i):          # stressed on the ending: лежа' and the like
                yield stem.replace("'", "") + vowel + "'" + tail
            elif "'" in stem:
                yield stem + vowel + tail
    if name == "adjectives" and not cell["comparative"] and cell["short_f"]:
        f = cell["short_f"]
        if f.endswith("а'") and not re.search(r"[гкх]а'$", f):
            yield f[:-2] + "е'е"
        elif "'" in f and re.search(r"[^гкх]а$", f):
            yield f[:-1] + "ее"


def main(folder):
    table, extra = {}, {}
    for name in ("nouns", "verbs", "adjectives", "others"):
        with open(Path(folder) / f"{name}.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                for col, cell in row.items():
                    if col in SKIP or not isinstance(cell, str):
                        continue
                    seen = set()
                    for form in re.split(r"[,;/ ]+", cell):
                        r = reading(form)
                        if r is None or r[0] in seen:        # a second variant of the same form: the first is the norm
                            continue
                        seen.add(r[0])
                        what = " ".join(filter(None, (NAMES.get(p, p) for p in col.split("_"))))
                        table.setdefault(r[0], {}).setdefault(r[1:], []).append(f"{row['bare']}, {what}")
                for form in derived(name, row):
                    if (r := reading(form)) is not None:
                        extra.setdefault(r[0], set()).add(r[1:])
    for form, rs in extra.items():                           # the tables' own forms win; two readings: not certain
        if len(rs) == 1 and form not in table:
            table[form] = {next(iter(rs)): []}
    out = Path(__file__).parent / "data/ru_stress.tsv.gz"
    with gzip.GzipFile(out, "wb", 9, mtime=0) as z:
        for form in sorted(table):
            rs = table[form]
            z.write((form + "\t" + "|".join(
                f"{i}{'ё' if yo else ''}" + (":" + "; ".join(dict.fromkeys(ws[:4])) if len(rs) > 1 else "")
                for (i, yo), ws in rs.items()) + "\n").encode())
    print(f"{len(table)} forms, {sum(len(v) > 1 for v in table.values())} with several readings, "
          f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
