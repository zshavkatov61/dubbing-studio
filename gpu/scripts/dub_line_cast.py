"""Who says every line, decided from the script - before the lines are built (one voice per CHARACTER in the dub).

The diarization groups voices by sound only. In a show with many characters, shouting and effects that is not enough:
2026-12-16, "They Called Him Powerless" (25 min, en): 11 voice groups, nearly every one a mix of characters - Chairman
Vance (28 phrases) had no group of his own and spoke with Owen's voice everywhere, and phrases of two or three people
were one line. Checked by hand on the 222 phrases of the four main characters: 156 had the right voice. Naming the
groups (the older dub_roles.py) and moving single lines (dub_line_moves.py) cannot repair that.
Here the words are cut into phrases (voice group change, sentence end, pause) and GLM names the speaker of each:
  1. --video: it looks at one frame per phrase (LOOK frames a request) and says who is on screen and whether his mouth
     is open. The script alone does not name everybody: in the first scene a monster holds a woman, her son cries for
     help - the monster spoke as the hero and the son as "a man in the crowd" in every run without the frames;
  2. one request: the cast (one entry per person, whatever he is called, with his looks) and the story;
  3. blocks of ~BLOCK phrases in parallel, each with the whole script, the cast and the story. The voice group and the
     pitch of a phrase are hints. Short blocks keep the reasoning short: one request for everything ran out of tokens
     (10 minutes of reasoning, no answer - three times out of four that day).
  4. every block is answered VOTES times and the majority names the speaker; where the answers differ, the phrase's own
     voice (CAM++ fingerprint) chooses among the characters they named;
  5. a frame often shows the listener, and every answer then names him: a phrase that sounds like a main character and
     not like the one it was given to goes to the main character (by_ear);
  6. one request sorts the phrases of bit parts and of "a man in the crowd" by person: every one has his own voice.
  7. SONG_VOTES answers say which phrases are sung - a song playing over a scene, a theme, somebody singing: "song" on
     the words. A song is not dubbed (2026-12-23: a restaurant singer's 63 phrases were translated and spoken over the
     music; the hand-made dub of that episode leaves every one of them alone). It is asked of the phrases, not of the
     characters: one cast of that episode had the singer and a woman collecting money as one person.
Checked by hand, the labels corrected from the frames (227 phrases): 202-208 right from the script alone, 215-226 with
the frames (seven runs, five of them 225-226; 2026-12-17). (The voice alone found the right one of the four main
characters in 96 of 163.) On three other series the frames gave 9 long phrases to the listener ("I am thinking of
divorcing your son" to the mother-in-law); by_ear took 8 of them back and moved nothing in this one.
Every finished request is saved (line_cast_partial.json): a step stopped because the LLM server went away continues
with the missing blocks. A phrase without an answer keeps its voice group's most frequent character.
The words get the character's label (CHR_01 = the one who speaks most; the diarization's stays in speaker_diar), so
everything after - lines, script, translation, voicing - works with characters.
Usage: dub_line_cast.py <set dir> <speaker words json> --lang en [--title T] [--voiceprint-python envs/nemotron python]
       [--video source.mp4]   (env: envs/dub; needs stems/)
  8. a "man" whose phrases all sound like a woman's (high_men): three answers with his frames say whether a woman is
     heard on the phone while the man on screen listens - she becomes a woman, for the grammar of the translation
     too. Otherwise his voice stays as it is: a high voice alone can be his own (a youth in an anime at 324-385 Hz).
  9. a voice-over reader (read_over): in a programme where part of the cast speaks another language one woman reads
     the translation for all of them - the men, and a heroine who has her own voice in other scenes. Her phrases are
     found by the voice (the men's high phrases in ONE voice, then every phrase in it) and marked "read" in the words.
     A man she reads all of is asked about as in 8 - with the frames of the cast's other men: seen as one of them he
     is a listener's face, and the phrases go to the women of that conversation by turns - and otherwise gets a voice
     made from a description (line_cast.json "male_voice" -> dub_episode_tts.py), a second such woman too
     ("female_voice"). The voicing gives a read line its character's own voice. 2026-12-24, "Rangsiz gullar": 61
     phrases of 8 characters; the dub had copied her for all of them - a doorman spoke as a woman, two women in one
     scene had one voice.
 10. a phone call (phone_sides): the far side's voice has no lows, so a phrase shows its side; one given to the wrong
     side changes hands. A word before a comma joins its sentence (comma_heads).
-> the words file relabelled, <set>/roles.json {label: "Name, role, a man"}, <set>/line_cast.json, roles_log.json"""
import argparse
import base64
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dub_text import SRC_LANG

BLOCK = 70           # phrases per request
VOTES = 3            # answers per block; the majority names the speaker (one answer alone: 86-92 % right, see above)
VOTE_COS = 0.1       # one answer's weight against the voice's cosine
MAIN = 20            # phrases all the answers agree on: so many make a voice the answers can be checked against
OWN = 5              # ... and so many a voice a phrase can be said not to have
EAR_S = 1.0          # s: a shorter phrase's fingerprint is not trusted against the answers
EAR_COS = 0.55       # the main character's voice is this close ...
EAR_GAP = 0.3        # ... closer than the phrase's own character's by this much ...
EAR_PITCH = 1.2      # ... and the phrase's pitch is within this factor of his usual one
WORKERS = 8          # the key's limit (glm_client keeps it across all runs)
PAUSE = 0.8          # s: a longer pause starts a new phrase
SONG_VOTES = 3       # answers about the sung phrases; most of them must agree - a spoken line taken for a song stays foreign
VERSE_S = 45         # s: verses this close are one song
HIGH_P20, HIGH_MED, HIGH_N = 190, 200, 4  # Hz, phrases: a man who is never lower; a shouting one has calm phrases too
AGES = ("young adult", "middle-aged", "elderly")
READ_COS = 0.6       # a phrase this close to the reader's voice is read by her (her phrases 0.58-0.90, the others' < 0.47)
READ_N = 4           # so many phrases of men in one woman's voice make a reader
READ_ALL = 0.8       # a character with this share of his phrases read has no voice of his own in the programme
READ_NEAR = 20       # s: a woman the reader speaks for this close is in the same conversation
READ_HZ = 300        # the reader speaks: her phrases' median pitch is under this (men who shout: 346-356 Hz)
READ_OWN = 0.5       # ... and her voice is not the man's own: its cosine to his low phrases is under this (the same
                     # man shouting 0.48-0.61, a reader 0.39)
THIN_DB = -18.0      # a voice's 150-400 Hz this far under its 600-3400 Hz: it comes through a phone (dub_pitch.py),
THIN_HZ = 360.0      # which a phrase shows only below this pitch (a higher voice has nothing down there anyway)
FULL_DB = -8.0       # ... and above this it is a full voice; between the two a phrase does not show its side
SIDE_S = 60          # s around a phrase: its character's other phrases there show on which side of the call he is
SIDE_N = 3           # ... so many of them at least
COMMA = 0.2          # s: after a comma a shorter one does ("...and I'll kill her, | Mom." - two people)
LOOK = 15            # video frames per request
LOOK_PASSES = 3      # times a phrase without a description is asked for
ENDS = ".?!。？！؟…"
GEN = {"man": "a man", "woman": "a woman", "boy": "a boy", "girl": "a girl"}
MODEL = "GLM-5.3-Flash-NVFP4"
OTHER = [dict(id="XM", name="Another man", role="a bit part not in this cast, or a man in the crowd", gender="man"),
         dict(id="XW", name="Another woman", role="a bit part not in this cast, or a woman in the crowd",
              gender="woman")]

RULES = (
    "Phrases come from speech recognition: number [time] voice-group pitch: words. The voice group is an automatic "
    "guess by sound and only a weak hint: one group often mixes several characters, and one character is often split "
    "over several groups. The pitch is of that phrase; shouting raises it.\n"
    "Decide from the story: who is addressed and who answers, names and forms of address, what each character knows "
    "and wants. A sentence cut into pieces has one speaker. The speaker can change inside a voice group.")
LOOK_RULES = (
    "\nAfter the words, in [ ]: what one video frame in the middle of the phrase shows - the person on screen and "
    "whether his mouth is open. The person with the open mouth is usually the speaker, and that is stronger evidence "
    "than the voice group; a closed mouth or 'not visible' says little (the speaker can be off screen or a narrator, "
    "the frame can show the listener). The recognition sometimes joins two people's words into one sentence: a short "
    "cry before or after a comma (a name, a call, 'no') that falls on another person with an open mouth is that "
    "person's. The frames were described in separate batches: one person can be worded in several ways.")


def phrases(words):
    """Words (time order) -> phrases of one voice group: cut at a group change, a sentence end, a pause (after a comma
    a short one)."""
    out, cur = [], []
    for w in words:
        if cur:
            gap, last = w["start"] - cur[-1]["end"], cur[-1]["word"].rstrip()[-1:]
            if (w["speaker"] != cur[-1]["speaker"] or gap >= PAUSE or last in ENDS
                    or (last in ",，、" and gap >= COMMA)):
                out.append(cur)
                cur = []
        cur.append(w)
    return out + ([cur] if cur else [])


def blocks(ph, size=BLOCK):
    """[(first, last)] phrase numbers (from 1): about `size` each, cut at the longest pause near the border."""
    n = len(ph)
    k = max(1, round(n / size))
    cuts = [0]
    for i in range(1, k):
        at, reach = round(i * n / k), max(1, size // 5)
        near = range(max(cuts[-1] + 1, at - reach), min(n - 1, at + reach) + 1)
        cuts.append(max(near, key=lambda j: ph[j][0]["start"] - ph[j - 1][-1]["end"]))
    cuts.append(n)
    return [(a + 1, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def expand(text, ids, a, b):
    """"1-3A 4B 5-6A" -> {1: "A", ...}: numbers inside a..b and known characters only."""
    out = {}
    for x, y, c in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?\s*[:=]?\s*([A-Z]+)(?![a-z])", text):
        if c in ids:
            for i in range(int(x), int(y or x) + 1):
                if a <= i <= b:
                    out[i] = c
    return out


def numbers(text, allowed):
    """"1-3 7" -> [1, 2, 3, 7]: the allowed ones."""
    out = []
    for x, y in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", str(text)):
        out += [i for i in range(int(x), min(int(y or x), int(x) + 5000) + 1) if i in allowed]
    return out


def found_json(msg):
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S)
    mm = re.search(r"\{.*\}", content, re.S)
    try:
        return json.loads(mm.group(0)) if mm else None
    except ValueError:
        return None


def clean_cast(chars):
    """The model's character list -> [{"id", "name", "role", "gender"}] with usable, unique ids."""
    out, seen = [], set()
    for c in chars if isinstance(chars, list) else []:
        i = str((c or {}).get("id") or "").strip().upper()
        if re.fullmatch(r"[A-Z]+", i) and i not in seen | {"XM", "XW"}:
            seen.add(i)
            out.append(dict(id=i, name=str(c.get("name") or "").strip(), role=str(c.get("role") or "").strip(),
                            gender=str(c.get("gender") or "unknown").strip().lower(),
                            looks=str(c.get("looks") or "").strip()))
    return out


def majority(answers):
    """[{number: id}] -> ({number: the id most answers gave (a tie: the earliest answer's)}, {number: [ids]})"""
    votes = defaultdict(list)
    for a in answers:
        for i, c in a.items():
            votes[int(i)].append(c)
    return {i: max(cs, key=lambda c: (cs.count(c), -cs.index(c))) for i, cs in votes.items()}, dict(votes)


def by_voice(who, votes, prints):
    """Phrases the answers differ on: among the characters they named, the one whose voice is closest (the mean
    fingerprint of the phrases every answer gave him); each answer counts VOTE_COS. -> {number: id} of the changes"""
    import numpy as np

    sums = {}
    for i, v in prints.items():
        if len(set(votes.get(i, []))) == 1:
            sums[who[i]] = sums.get(who[i], 0) + np.array(v)
    mean = {c: v / (np.linalg.norm(v) or 1.0) for c, v in sums.items()}
    out = {}
    for i, cs in votes.items():
        if len(set(cs)) > 1 and i in prints:
            v = np.array(prints[i])
            best = max(dict.fromkeys(cs), key=lambda c: (float(v @ mean[c]) if c in mean else 0.0)
                       + VOTE_COS * cs.count(c))
            if best != who[i]:
                out[i] = best
    return out


def by_ear(who, votes, prints, ph, pitch, crowd=()):
    """Phrases every answer gave to the wrong voice: the frame showed the listener or the next shot, and the answers
    followed it. A phrase of EAR_S and more that sounds like a main character (MAIN phrases all the answers agree on;
    cosine EAR_COS, the pitch within EAR_PITCH of his median) and not like its own (lower by EAR_GAP; OWN phrases) is
    the main character's. A character's voice is the mean of his agreed phrases without the phrase itself and without
    those closer to a main character than to him - they may be the same mistake (four of a shadow soldier's eight
    phrases were the hero's thoughts, spoken over the beast's picture). The fingerprint alone is not enough: a woman
    announcing in a hall was as close to the hero as his own phrases are, at a pitch a third above his.
    `pitch`: Hz per phrase, `crowd`: ids that are not one person. -> {number: id} of the changes"""
    import statistics

    import numpy as np

    def unit(v):
        return v / (np.linalg.norm(v) or 1.0)

    p = {i: np.array(v) for i, v in prints.items() if who.get(i) not in (None, *crowd)}
    mine = defaultdict(list)
    for i in p:
        if len(set(votes.get(i, []))) == 1:
            mine[who[i]].append(i)
    main = {c: unit(sum(p[i] for i in ns)) for c, ns in mine.items() if len(ns) >= MAIN}
    usual = {c: statistics.median(hz) for c in main if (hz := [pitch[i - 1] for i in mine[c] if pitch[i - 1]])}

    def own(i, without, least):
        ns = [j for j in mine[who[i]] if j not in without]
        return float(p[i] @ unit(sum(p[j] for j in ns))) if len(ns) >= least else None

    def other(i):
        return max(((float(p[i] @ m), c) for c, m in main.items() if c != who[i]), default=(0.0, None))

    doubt = {i for ns in mine.values() for i in ns
             if (s := own(i, {i}, OWN - 1)) is not None and other(i)[0] >= max(0.5, s)}
    out = {}
    for i in p:
        if len(mine[who[i]]) >= OWN and ph[i - 1][-1]["end"] - ph[i - 1][0]["start"] >= EAR_S:
            s, (best, c) = own(i, doubt | {i}, 3), other(i)
            hz = pitch[i - 1]
            if (s is not None and best >= EAR_COS and best - s >= EAR_GAP and hz and c in usual
                    and max(hz / usual[c], usual[c] / hz) <= EAR_PITCH):
                out[i] = c
    return out


def phone_sides(who, ph, pitch, low):
    """Phrases on the wrong side of a phone call. The programme cuts the lows of the far side's voice, so a phrase
    shows its side: one with a full voice among its character's phrases that are all thin (SIDE_N and more within
    SIDE_S, eight in ten) is not his, nor a thin one among full ones. It goes to the other character speaking there
    on its side, if the pitch is his (within 1.35x of his median); a phrase too short for a pitch goes only together
    with the phrase next to it. 2026-12-24, "Rangsiz gullar": the father's "Is everything all right? What is it?" at
    125 Hz was given to the psychologist who phones him and dubbed in her voice, her "All right," at 263 Hz to him.
    `low`: dub_pitch.lows_db per phrase. -> {number: id} of the changes"""
    import statistics

    told = {}
    for i in who:
        if low[i - 1] is not None and low[i - 1] > FULL_DB:
            told[i] = False
        elif low[i - 1] is not None and low[i - 1] < THIN_DB and pitch[i - 1] and pitch[i - 1] < THIN_HZ:
            told[i] = True
    at = {i: ph[i - 1][0]["start"] for i in who}
    hz = defaultdict(list)
    for i, c in who.items():
        if pitch[i - 1]:
            hz[c].append(pitch[i - 1])
    usual = {c: statistics.median(v) for c, v in hz.items()}
    out, later = {}, {}
    for i, thin in told.items():
        mine = [told[j] for j in told if j != i and who[j] == who[i] and abs(at[j] - at[i]) <= SIDE_S]
        if len(mine) < SIDE_N or sum(x != thin for x in mine) < 0.8 * len(mine):
            continue
        there = Counter(who[j] for j in told if who[j] != who[i] and told[j] == thin and abs(at[j] - at[i]) <= SIDE_S / 2)
        best = there.most_common(1)[0][0] if there else None
        if best and not pitch[i - 1]:
            later[i] = best
        elif best and usual.get(best) and max(pitch[i - 1] / usual[best], usual[best] / pitch[i - 1]) <= 1.35:
            out[i] = best
    now = {**who, **out}
    for i, best in later.items():                                     # no pitch: with the phrase next to it
        if any(now.get(j) == best and abs(at[j] - at[i]) <= 1.5 for j in (i - 1, i + 1) if j in at):
            out[i] = best
    return out


def comma_heads(who, ph, pitch):
    """One word before a comma, the rest of the sentence within 0.5 s in another character's mouth though the sound put
    both in one voice group ("Xoʻp, | sogʻ boʻling." - "All right, | goodbye": the first word had gone to the man she
    was talking to): the word is the sentence's speaker's, unless its pitch says another voice. A long phrase before
    the comma is left alone ("...and I'll kill her, | Mom." is two people). -> {number: id} of the changes"""
    out = {}
    for i in range(1, len(ph)):
        u, v = ph[i - 1], ph[i]
        a, b = pitch[i - 1], pitch[i]
        if (len(u) == 1 and len(v) >= 2 and u[-1]["word"].strip().endswith(",") and who.get(i) != who.get(i + 1)
                and i + 1 in who and v[0]["start"] - u[-1]["end"] <= 0.5 and u[0]["speaker"] == v[0]["speaker"]
                and not (a and b and max(a / b, b / a) > 1.3)):
            out[i] = who[i + 1]
    return out


def sung(answers):
    """[[phrase numbers]] -> the numbers more than half of the answers give."""
    n = Counter(i for a in answers for i in set(a))
    return sorted(i for i, k in n.items() if 2 * k > len(answers))


def between_verses(songs, ph, who):
    """A scrap of a verse the answers passed over ("oʻmin bedalo.", a Turkish song in an Uzbek script): up to 3 words of
    the character who sings within VERSE_S before and after it. Longer phrases there can be speech."""
    out = set(songs)
    for i, u in enumerate(ph, 1):
        if i not in out and len(u) <= 3:
            mine = [ph[j - 1] for j in songs if who.get(j) == who.get(i)]
            if (any(0 <= u[0]["start"] - v[-1]["end"] <= VERSE_S for v in mine)
                    and any(0 <= v[0]["start"] - u[-1]["end"] <= VERSE_S for v in mine)):
                out.add(i)
    return out


def find_songs(ask, head, people, story, n, saved, save):
    """The phrases that are sung, by the majority of SONG_VOTES answers (saved["songs"]: a resumed run asks only for the
    missing ones). No majority can form without two answers: then nothing is a song."""
    system = ("You prepare a TV programme for dubbing. Speech is dubbed, songs are not: they keep their original sound. "
              "Find the phrases that are SUNG: the lyrics of a song playing over a scene, of an opening or ending "
              "theme, of somebody singing on screen.\nHow lyrics look in this script: short verse lines at regular "
              "times one after another, verses that come again, words that answer nobody and fit no conversation, a "
              "love or grief poem in the middle of a scene without dialogue; the recognition often writes a song in "
              "another language as garbled words.\nNOT sung: talk about a song, a voice-over that tells the story or "
              "gives thoughts (a poetic one too), prayers, curses, crying, shouts, a repeated 'no, no'. A character "
              "who sings also speaks: only the sung phrases count. A spoken phrase between two verses is not sung. In "
              "doubt it is speech. Keep the reasoning short. Reply with JSON only: "
              '{"songs": "119-142 148-152"} - numbers and ranges of all sung phrases, "" when nobody sings.')

    def good(d):
        return numbers(d["songs"], range(1, n + 1)) if isinstance((d or {}).get("songs"), (str, list)) else None

    def one(vote):
        got = ask(system, head + f"Cast:\n{people}\n\nStory: {story}\n\nWhich phrases are sung?", good,
                  f"songs/{vote}", 6000)
        if got is not None:
            saved["songs"][str(vote)] = got
            save()

    saved.setdefault("songs", {})
    with ThreadPoolExecutor(SONG_VOTES) as ex:
        list(ex.map(one, [v for v in range(SONG_VOTES) if str(v) not in saved["songs"]]))
    return sung(saved["songs"].values()) if len(saved["songs"]) > 1 else []


def high_men(who, cast, pitch, skip=()):
    """Characters called men whose voice is a woman's in every phrase, also the lowest ones. In 8 programmes with 101 men
    only such cases and one "man in the crowd" were found; heroes who shout a lot have low phrases. -> [id]"""
    out = []
    for c in cast:
        hz = sorted(pitch[i - 1] for i, k in who.items() if k == c["id"] and i not in skip and pitch[i - 1])
        if (c["gender"] == "man" and "@SPK" not in c["id"] and len(hz) >= HIGH_N
                and hz[len(hz) // 5] >= HIGH_P20 and hz[len(hz) // 2] >= HIGH_MED):
            out.append(c["id"])
    return out


def read_over(who, cast, pitch, prints, skip=()):
    """Phrases a voice-over reader says for the characters: one voice (a woman's) speaks the translation of everybody
    whose own language is another. Found by the men: READ_N of their high phrases in ONE voice, of two men at least,
    one of whom never sounds low; then every phrase in that voice is hers, a woman's too. Men who shout also have high
    phrases that sound alike ("They Called Him Powerless": 34 of them, with bit parts who only shout): a reader speaks,
    at a woman's pitch (READ_HZ), and her voice is not the voice of the man's low phrases (READ_OWN); boys are voiced
    by women everywhere and do not count. A phrase too short for a fingerprint goes with its neighbours.
    -> {number}"""
    import statistics

    import numpy as np

    def unit(v):
        return v / (np.linalg.norm(v) or 1.0)

    men = {c["id"] for c in cast if c["gender"] == "man" and "@SPK" not in c["id"]}
    p = {i: np.array(v) for i, v in prints.items() if i in who and i not in skip}
    seed = [i for i in p if who[i] in men and (pitch[i - 1] or 0) >= HIGH_MED]
    if len(seed) < READ_N:
        return set()
    near = {i: [j for j in seed if float(p[i] @ p[j]) >= READ_COS - 0.1] for i in seed}
    core = near[max(seed, key=lambda i: len(near[i]))]              # the voice most of them share
    m = unit(sum(p[i] for i in core))
    core = [i for i in seed if float(p[i] @ m) >= READ_COS]
    low = defaultdict(list)                                          # the men's own voices
    for i in p:
        if who[i] in men and 0 < (pitch[i - 1] or 0) < HIGH_P20:
            low[who[i]].append(i)
    parts = {who[i] for i in core}
    if (len(core) < READ_N or len(parts) < 2 or all(low[c] for c in parts)
            or statistics.median(pitch[i - 1] for i in core) > READ_HZ):
        return set()
    m = unit(sum(p[i] for i in core))
    if any(len(low[c]) >= OWN and float(unit(sum(p[i] for i in low[c])) @ m) >= READ_OWN for c in parts):
        return set()
    m = unit(sum(v for v in p.values() if float(v @ m) >= READ_COS + 0.1))
    out = {i for i, v in p.items() if float(v @ m) >= READ_COS}
    known = sorted(p)
    for i in sorted(set(who) - set(p) - set(skip)):                  # no fingerprint: as the phrases around it
        around = [j for j in (max((k for k in known if k < i), default=None),
                              min((k for k in known if k > i), default=None)) if j is not None and abs(j - i) <= 3]
        if around and all(j in out for j in around):
            out.add(i)
    return out


def read_only(who, read, cast, pitch, known, skip=()):
    """Characters without a voice of their own. A man: the reader says a phrase of his and none of his phrases is low
    (a doorman with three phrases, one too short to tell the voice). A woman: READ_ALL of her phrases with a
    fingerprint (known) are the reader's. -> [id], most phrases first"""
    men = {c["id"] for c in cast if c["gender"] == "man"}
    n, r, low = Counter(), Counter(), Counter()
    for i, c in who.items():
        if i not in skip:
            low[c] += 0 < (pitch[i - 1] or 0) < HIGH_P20
            if i in known or i in read:
                n[c] += 1
                r[c] += i in read
    return sorted((c for c in n if r[c] and (not low[c] if c in men else r[c] >= READ_ALL * n[c])), key=lambda c: -n[c])


def women_there(k, who, ph, read, cast):
    """The women the reader also speaks for in the conversation of k's phrases (within READ_NEAR s) -> [id], the one
    with most phrases there first; []: nobody."""
    women = {c["id"] for c in cast if c["gender"] in ("woman", "girl")}
    mine = [ph[i - 1] for i in who if who[i] == k]
    n = Counter(who[i] for i in sorted(read) if who[i] in women and any(
        abs(ph[i - 1][0]["start"] - u[0]["start"]) <= READ_NEAR for u in mine))
    return [c for c, _ in n.most_common()]


def turn(i, who, ph, there):
    """Which of the women `there` says phrase i of a bit part that was only a listener's face: they take turns, so
    between two phrases of the same woman (within 5 s) it is the other one's; else the first of `there`."""
    def close(j):
        a, b = (ph[j - 1], ph[i - 1]) if j < i else (ph[i - 1], ph[j - 1])
        return b[0]["start"] - a[-1]["end"] <= 5

    near = [who[j] for j in (i - 1, i + 1) if j in who and close(j)]
    if len(near) == 2 and near[0] == near[1] and near[0] in there and len(there) > 1:
        return next(c for c in there if c != near[0])
    return there[0]


def age_of(c):
    """An age for a voice made from a description, from what the cast says about the character."""
    t = f"{c['name']} {c['role']}".lower()
    return ("elderly" if re.search(r"\b(old|older|elderly|aged|grand\w+|gray|grey)\b", t) else
            "young adult" if re.search(r"\b(young|girl|boy|student|daughter|son)\b", t) else "middle-aged")


def listener(answers, names):
    """The man of the cast (one of names) most of the answers saw in the bit part's frames, None: nobody. He has his
    own phrases; in these frames he listens while the reader speaks for somebody else."""
    n = Counter(next((m for m in names if m.lower() == str(a.get("seen") or "").strip().lower()), None) for a in answers)
    n.pop(None, None)
    best = max(n, key=n.get, default=None)
    return best if best and n[best] >= 2 and 2 * n[best] > len(answers) else None


def man_voice(a, c, reader):
    """The age of the voice to make for man c who sounds like a woman, None: his voice stays. Only a man the
    voice-over reader speaks for gets one - her voice is not his whatever the answer `a` says. A high voice without a
    reader can be the character's own: asked about the hunter's younger brother in an anime (324-385 Hz, a woman's
    voice as boys and youths have there) the answers said "a man, on screen" - at 125 Hz he would be somebody else."""
    if not reader:
        return None
    return a["age"] if a and a["age"] in AGES else age_of(c)


def whose_voice(answers):
    """[{"speaker": "man" | "woman" | "unsure", ...}] -> the first answer of the majority; None: no majority, unsure."""
    n = Counter(a["speaker"] for a in answers)
    best = max(n, key=n.get, default=None)
    if best in ("man", "woman") and n[best] >= 2 and 2 * n[best] > len(answers):
        return next(a for a in answers if a["speaker"] == best)
    return None


def ask_voice(request, head, c, mine, pics, saved, save, she="", others="", faces=()):
    """A man with a woman's voice: who is it? mine: his phrases as script lines, pics: [(number, data URL)]. she: the
    woman a voice-over reader speaks for in the same conversation - his phrases may be hers, shown over a listener;
    others: the looks of the cast's other men, faces: [(name, data URL)] frames of them to compare his with."""
    if she:
        text = (head + f"In the cast there is a man: {c['name']}: {c['role']}. In his scenes ONE voice-over reader, a "
                f"woman, reads the translation for everybody, so the voice does not tell who speaks. In the same "
                f"conversation she also reads for {she}. Read that conversation in the script above, phrase by phrase: "
                "who answers whom? Either\n"
                f"- his phrases are a woman's ({she}): they continue what she says or answer what is said to HER, and the man in "
                "the frames only stands by, listens, smokes, has his back to the camera or his mouth shut - above all "
                "when he looks like another man of the cast, who has phrases of his own elsewhere"
                + (f" ({others})" if others else "") + ': "woman"; or\n'
                "- a man of his own takes part in the conversation and says them, his mouth open in the frames, spoken "
                'to as a man: "man".\n'
                'Not clear: "unsure".\n\nHis phrases:\n' + "\n".join(mine)
                + ("\n\nFirst come frames of other men of the cast, then frames from the middle of his phrases. "
                   "Compare the faces, the hair and the clothes: is the man in his frames one of those men?"
                   if pics and faces else "\n\nFrames from the middle of his phrases follow." if pics else "")
                + "\n\nKeep the reasoning short. Reply with JSON only: "
                '{"speaker": "man|woman|unsure", "name": "who speaks, 1-4 words, no commas", "role": "short role and '
                'relation to the others, in English", "age": "young adult|middle-aged|elderly"'
                + (', "seen": "the man of the cast he is in his frames: that name exactly as given, or empty"}'
                   if pics and faces else "}"))
    else:
        text = ""
    text = text or (head + f"In the cast there is a man: {c['name']}: {c['role']}. All his phrases sound like a WOMAN'S voice. "
            "Find out why. Either\n"
            "- the cast is wrong: a woman speaks - on the phone, off screen, behind the door - and the man in the frames "
            "only listens (one man on screen in both sides of a phone call is the one who listens to the other side; he "
            'has his own phrases under another name): "woman"; or\n'
            "- he is right there and says these phrases himself, a man by his looks and by how he is spoken to, and the "
            'programme gave him a woman\'s voice (one woman reads several parts): "man".\n'
            'Not clear: "unsure".\n\nHis phrases:\n' + "\n".join(mine)
            + ("\n\nFrames from the middle of his phrases follow." if pics else "")
            + "\n\nKeep the reasoning short. Reply with JSON only: "
            '{"speaker": "man|woman|unsure", "name": "who speaks, 1-4 words, no commas", "role": "short role and '
            'relation to the others, in English", "age": "young adult|middle-aged|elderly"}')
    parts = [dict(type="text", text=text)]
    for name, url in faces if pics else ():
        parts += [dict(type="text", text=f"{name}, another man of the cast:"), dict(type="image_url", image_url=dict(url=url))]
    for n, url in pics:
        parts += [dict(type="text", text=f"Phrase {n}:"), dict(type="image_url", image_url=dict(url=url))]

    def good(d):
        a = {k: str((d or {}).get(k) or "").strip() for k in ("speaker", "name", "role", "age", "seen")}
        a["speaker"] = a["speaker"].lower()
        return a if a["speaker"] in ("man", "woman", "unsure") else None

    def one(vote):
        try:
            got = request([dict(role="user", content=parts if pics else text)], f"voice {c['id']}/{vote}", 5000, good)
        except urllib.error.HTTPError as e:  # the check is an extra: the cast stands without it
            print(f"voice of {c['name']}: HTTP {e.code}", flush=True)
            return
        if got:
            saved[f"{c['id']}/{vote}"] = got
            save()

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, [v for v in range(3) if f"{c['id']}/{v}" not in saved]))
    return whose_voice([saved[k] for k in (f"{c['id']}/{v}" for v in range(3)) if k in saved])


def fill(who, ph):
    """A phrase the model left out: its voice group's most frequent character, else the nearest phrase's."""
    by = defaultdict(Counter)
    for i, c in who.items():
        by[ph[i - 1][0]["speaker"]][c] += 1
    missing = [i for i in range(1, len(ph) + 1) if i not in who]
    full = dict(who)
    for i in missing:
        g = by.get(ph[i - 1][0]["speaker"])
        full[i] = g.most_common(1)[0][0] if g else who[min(who, key=lambda j: abs(j - i))]
    return full, missing


def bit_ids(cast):
    """Ids that are not one person: another man / woman, a man / woman in the crowd."""
    return {c["id"] for c in cast if c["id"] in ("XM", "XW") or re.search(r"\bcrowd\b", c["name"].lower())}


def split_others(who, ph, cast, people=()):
    """"Another man / woman" and "a man in the crowd" are not one person: one entry per person as GLM sorted them
    (people: [{"name", "gender", "phrases"}]), the rest one per voice group (XM@SPK_07). -> (who, cast)"""
    by_id = {c["id"]: c for c in cast}
    bits = bit_ids(cast)
    left = {i for i, c in who.items() if c in bits}
    who, extra = dict(who), []
    for n, p in enumerate(people, 1):
        mine = [i for i in dict.fromkeys(numbers(p.get("phrases") or "", left)) if i in left]
        name = str(p.get("name") or "").strip()
        if mine and name:
            extra.append(dict(id=f"P@{n}", name=name, role="a bit part", gender=str(p.get("gender") or "").lower()))
            left -= set(mine)
            who.update(dict.fromkeys(mine, f"P@{n}"))
    for i in sorted(left):
        who[i] = f"{who[i]}@{ph[i - 1][0]['speaker'].rstrip('?')}"
    extra += [dict(by_id[k.split("@")[0]], id=k) for k in sorted({who[i] for i in left})]
    return who, [c for c in cast if c["id"] not in bits] + extra


def labels_of(who, ph):
    """Character id -> label: CHR_01 speaks most."""
    t = Counter()
    for i, c in who.items():
        t[c] += ph[i - 1][-1]["end"] - ph[i - 1][0]["start"]
    return {c: f"CHR_{n:02d}" for n, (c, _) in enumerate(t.most_common(), 1)}


def describe(cast, labels):
    """roles.json: "Name, role, a man" per label. The voicing pools references by the name (the text before the first
    comma), so a name has no comma and no two characters share one."""
    roles, used = {}, Counter()
    for c in cast:
        if c["id"] not in labels:
            continue
        name = re.sub(r"\s*,\s*", " ", c["name"]) or c["role"].split(",")[0] or labels[c["id"]]
        used[name.lower()] += 1
        if used[name.lower()] > 1:
            name = f"{name} {used[name.lower()]}"
        roles[labels[c["id"]]] = ", ".join(p for p in (name, c["role"], GEN.get(c["gender"])) if p)
    return roles


def spoken_end(u):
    """The end of a phrase whose last word the recognition stretched over the music or silence after it ("ol.." 6.6 s
    long): 0.2 s a letter + 0.5 s, at least 1.5 s for that word (dub_gaps.plausible_end). The fingerprint, the pitch
    and the frame of such a phrase were taken mostly from what follows it."""
    w = u[-1]
    return min(float(w["end"]), float(w["start"]) + max(1.5, 0.2 * len(re.sub(r"\W", "", w["word"])) + 0.5))


def lows(ph, stem):
    """How much of each phrase's voice is under 400 Hz, dB against its middle (dub_pitch.lows_db; None: too short)."""
    import soundfile as sf
    from dub_pitch import lows_db

    voc, sr = sf.read(str(stem), dtype="float32")
    voc = voc.mean(1) if voc.ndim > 1 else voc
    got = (lows_db(voc[int(u[0]["start"] * sr):int(min(spoken_end(u), u[0]["start"] + 4.0) * sr)], sr) for u in ph)
    return [None if v is None else round(v, 1) for v in got]


def pitches(ph, stem):
    """Median pitch of each phrase on the voice stem, Hz (None: too little voice)."""
    import librosa
    import numpy as np
    import soundfile as sf

    voc, sr = sf.read(str(stem), dtype="float32")
    voc = voc.mean(1) if voc.ndim > 1 else voc

    def one(u):
        y = voc[int(u[0]["start"] * sr):int(min(spoken_end(u), u[0]["start"] + 4.0) * sr)]
        if len(y) < 2048:
            return None
        f, v, _ = librosa.pyin(y, fmin=60, fmax=500, sr=sr, frame_length=1024)
        f = f[v & ~np.isnan(f)]
        return round(float(np.median(f))) if len(f) >= 8 else None

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, ph))


def frame(video, u):
    """The middle of the phrase as a data URL; None when the file has no picture there."""
    t = (u[0]["start"] + spoken_end(u)) / 2
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1", "-vf",
                            "scale=512:-2", "-f", "image2", "-c:v", "mjpeg", "-"], capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(r.stdout).decode() if r.stdout else None


def looks(ph, video, saved, request, join, lock):
    """{"number": "young man in a green jacket, mouth open"}: who is on screen while a phrase is spoken. A model that
    takes no pictures or a file without video: whatever there is ({}) - the script then decides alone."""
    have, off = saved.setdefault("looks", {}), threading.Event()

    def one(ns):
        shots = [] if off.is_set() else [(n, f) for n in ns if (f := frame(video, ph[n - 1]))]
        if not shots:
            return
        parts = [dict(type="text", text=(
            "One video frame per spoken phrase, in order. For each phrase: who is on screen, described in 3-7 words by "
            "what stays the same (age, sex, hair, build, clothes; a creature as what it is) - the same words for the "
            "same person every time - and whether the mouth is open as in speech. Several people: the one who speaks. "
            'Nobody\'s face visible: "not visible". Reply with JSON only: {"1": {"who": "...", "mouth_open": true}, '
            '...} - every phrase number once.'))]
        for n, f in shots:
            parts += [dict(type="text", text=f"Phrase {n}: {join.join(w['word'].strip() for w in ph[n - 1])}"),
                      dict(type="image_url", image_url=dict(url=f))]
        try:
            d = request([dict(role="user", content=parts)], f"frames {ns[0]}-{ns[-1]}", 4000) or {}
        except urllib.error.HTTPError as e:
            if e.code not in (400, 413, 415, 422):
                raise
            off.set()
            print(f"the model takes no pictures (HTTP {e.code}): the script decides alone", flush=True)
            return
        new = {str(n): f"{str(x['who']).strip()}, mouth {'open' if x.get('mouth_open') else 'closed'}"
               for n, _ in shots if isinstance(x := d.get(str(n)), dict) and x.get("who")}
        with lock:
            have.update(new)

    for _ in range(LOOK_PASSES):
        todo = [n for n in range(1, len(ph) + 1) if str(n) not in have]
        if not todo or off.is_set():
            break
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(one, [todo[i:i + LOOK] for i in range(0, len(todo), LOOK)]))
    return have


def fingerprints(ph, D, python):
    """{number: CAM++ fingerprint} of the phrases of 0.5 s and more (dub_voiceprints.py in its own environment);
    {} when it cannot be made - the majority then stands."""
    a, b = D / "line_cast_spans.json", D / "line_cast_prints.json"
    a.write_text(json.dumps({str(i): [u[0]["start"], spoken_end(u)] for i, u in enumerate(ph, 1)}))
    try:
        subprocess.run([python, str(Path(__file__).parent / "dub_voiceprints.py"), str(D), "--spans", str(a), str(b)],
                       check=True, timeout=900)
        return {int(k): v for k, v in json.loads(b.read_text()).items()}
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        print(f"no voice fingerprints ({type(e).__name__}: {str(e)[:200]}): the majority decides", flush=True)
        return {}
    finally:
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)


def main():
    from glm_client import GLM

    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("words")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--title", default="")
    ap.add_argument("--voiceprint-python", default="", help="Python of envs/nemotron: the voice decides split votes")
    ap.add_argument("--video", default="", help="the source: one frame per phrase shows who speaks")
    args = ap.parse_args()
    D, wpath = Path(args.set_dir), Path(args.words)
    words = sorted((w for w in json.loads(wpath.read_text())), key=lambda w: w["start"])
    for w in words:  # a run stopped between its two writes: start from the diarization's labels again
        w["speaker"] = w.pop("speaker_diar", w["speaker"])
    ph = phrases([w for w in words if w.get("word", "").strip()])
    if not ph:
        raise SystemExit("no words to cast")
    part = D / "line_cast_partial.json"
    saved = json.loads(part.read_text()) if part.exists() else {}
    if saved.get("n") != len(ph):
        saved = {"n": len(ph), "pitch": pitches(ph, D / "stems/vocals_16k.wav"), "tries": [], "cast": None,
                 "blocks": {}}
    if "lows" not in saved:  # also a run stopped by an older version
        saved["lows"] = lows(ph, D / "stems/vocals_16k.wav")
    lock = threading.Lock()

    writing = threading.Lock()

    def save():
        with writing:  # three answers at once wrote one temporary file: the slower rename found it gone (2026-12-24)
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved, ensure_ascii=False))
            tmp.replace(part)

    save()
    join = "" if args.lang == "zh" else " "
    glm = GLM(MODEL, workers=WORKERS, n_jobs=3 + SONG_VOTES + VOTES * (len(ph) // BLOCK + 1) + len(ph) // LOOK, approved=True)
    stop = threading.Event()

    def live():
        while not stop.wait(30):
            line = glm.live_summary()
            if line:
                print(f"  {line}", flush=True)

    threading.Thread(target=live, daemon=True).start()

    def request(messages, what, max_tokens, good=lambda d: d, reply=None):
        """One request, logged -> what `good` makes of its JSON (None: no usable answer)."""
        t0 = time.perf_counter()
        r = glm.chat(messages, max_tokens=max_tokens, reasoning_effort="low")
        c = r["choices"][0]
        res = good(found_json(c["message"]))
        with lock:
            saved["tries"].append(dict(purpose=what, seconds=round(time.perf_counter() - t0 - glm.queued_s(), 1),
                                       usage=r.get("usage"), finish=c.get("finish_reason"),
                                       content=c["message"].get("content"), ok=res is not None))
            save()
            print(f"  {what}: {saved['tries'][-1]['seconds']} s, {(r.get('usage') or {}).get('completion_tokens')} "
                  f"tokens, {'ok' if res is not None else 'no answer'} ({c.get('finish_reason')})", flush=True)
        if reply is not None:
            reply.update(c["message"])
        return res

    def ask(system, user, good, what, max_tokens):
        """One answer that `good` accepts. Out of tokens while reasoning: once more with those notes."""
        notes = ""
        for _ in range(3):
            body = user + (f"\n\nYour notes from an earlier pass (they stop before the answer):\n{notes}\n\nNow give "
                           "the JSON, without further analysis." if notes else "")
            msg = {}
            res = request([{"role": "system", "content": system}, {"role": "user", "content": body}], what, max_tokens,
                          good, msg)
            if res is not None:
                return res
            notes = (msg.get("reasoning_content") or "")[-30000:]
        return None

    seen = looks(ph, args.video, saved, request, join, lock) if args.video else {}
    if args.video:
        save()
        print(f"who is on screen: {len(seen)} of {len(ph)} phrases", flush=True)
    rules = RULES + (LOOK_RULES if seen else "")

    def line(i):
        u, p = ph[i - 1], saved["pitch"][i - 1]
        return (f"{i} [{int(u[0]['start'] // 60)}:{u[0]['start'] % 60:04.1f}] {u[0]['speaker'].replace('SPK_', 'g')} "
                f"{f'{p}Hz' if p else '-'}: {join.join(w['word'].strip() for w in u)}"
                f"{f' [{seen[str(i)]}]' if str(i) in seen else ''}")

    script = "\n".join(line(i) for i in range(1, len(ph) + 1))
    head = (f"Programme ({SRC_LANG.get(args.lang, args.lang)}): {args.title or '-'}\n\nThe whole script, {len(ph)} "
            f"phrases:\n{script}\n\n")

    if not saved["cast"]:
        system = ("You prepare the cast of a TV programme for dubbing: every character gets one voice of his own.\n"
                  + rules + "\nList every person who speaks. A person called by different names (a name, a title, "
                  "'father', 'the captain') is ONE entry; say all the names in the role. Different people are never "
                  "one entry: a narrator, an announcer, a doctor, a nurse, a thug, a fan are each their own, and "
                  "people in a crowd are 'Man in the crowd' and 'Woman in the crowd', never a named character or his "
                  "follower. Nobody may be missing because the script never names him: an attacker, a monster, a "
                  "hostage-taker, a guard. Find them scene by scene: the one who threatens, the one who is "
                  "threatened, the one who begs for help and the one who comes to help are different people. Then "
                  "tell the story in "
                  "5-10 sentences with the names: who wants what, who is related to whom, secrets and wrong beliefs, "
                  "and in which time ranges the scenes play. Keep the reasoning short. Reply with JSON only: "
                  '{"characters": [{"id": "A", "name": "...", "role": "short role and relation to the others, in '
                  'English", "gender": "man|woman|boy|girl|unknown"'
                  + (', "looks": "how the frames describe him, every outfit"' if seen else "")
                  + '}], "story": "..."}; ids are capital letters.')

        def good(d):
            c = clean_cast((d or {}).get("characters"))
            return {"characters": c, "story": str(d.get("story") or "")} if c else None

        saved["cast"] = ask(system, head + "Give the cast and the story.", good, "cast", 8000)
        if not saved["cast"]:
            raise SystemExit("no cast list from GLM")
        save()
    cast = saved["cast"]["characters"] + OTHER
    ids = {c["id"] for c in cast}
    people = "\n".join(f"{c['id']} = {c['name']}: {c['role']} ({c['gender']})"
                       + (f"; on screen: {c['looks']}" if c.get("looks") else "") for c in cast)
    system = ("You work out who says every phrase of a TV programme for dubbing: a phrase given to the wrong character "
              "is heard in the wrong voice.\n" + rules + "\nShouts about a character from the crowd, an announcement "
              "or a staff answer are not the main characters' phrases. In every scene first settle who is there: a "
              "threat, the cry of the victim's family and the rescuer's words belong to different people, and a short "
              "cry inside another one's speech is usually someone else's. A man's phrase never goes to a woman or the "
              "other way round (a low pitch is a man's; a high one can be a shouting man's too). Keep the reasoning "
              "short: one pass over the phrases, no re-checking. Reply with JSON only: "
              '{"phrases": "12-14A 15B 16-17A"} - number or range, then the character\'s id; every number asked for '
              "exactly once, in order.")

    def block(job):
        (a, b), vote = job
        key = f"{a}-{b}/{vote}"
        if key in saved["blocks"]:
            return

        def good(d):
            got = expand(str((d or {}).get("phrases") or ""), ids, a, b)
            return got if len(got) >= 0.8 * (b - a + 1) else None

        got = ask(system, head + f"Cast:\n{people}\n\nStory: {saved['cast']['story']}\n\nGive the speaker of phrases "
                  f"{a} to {b}.", good, f"phrases {key}", 8000)
        if got:
            with lock:
                saved["blocks"][key] = got
                save()

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(block, [(ab, v) for v in range(VOTES) for ab in blocks(ph)]))
    who, votes = majority([saved["blocks"][k] for k in sorted(saved["blocks"], key=lambda k: k.split("/")[1])])
    if len(who) < 0.5 * len(ph):
        raise SystemExit(f"GLM named the speaker of {len(who)} of {len(ph)} phrases only")
    split = sorted(i for i, cs in votes.items() if len(set(cs)) > 1)
    prints = fingerprints(ph, D, args.voiceprint_python) if args.voiceprint_python else {}
    changed = by_voice(who, votes, prints) if split else {}
    who.update(changed)
    heard = by_ear(who, votes, prints, ph, saved["pitch"], bit_ids(cast))
    who, missing = fill({**who, **heard}, ph)
    sides = phone_sides(who, ph, saved["pitch"], saved["lows"])
    who.update(sides)
    heads = comma_heads(who, ph, saved["pitch"])
    who.update(heads)
    bits = sorted(i for i, c in who.items() if c in bit_ids(cast))
    if len(bits) > 1 and not saved.get("people"):
        system = ("You sort the bit parts of a TV programme for dubbing: everyone gets one voice of his own.\n" + rules
                  + "\nThe phrases asked for belong to people outside the main cast. Group them by person: the same "
                  "looks or the same scene and manner is one person; different looks or scenes far apart are different "
                  "people. A phrase with nobody visible goes to the person of its scene it fits, else to a person of "
                  "its own. Name each by what he is, 1-4 words without commas, every name different ('Monster', "
                  "'Man with a phone', 'Guard at the gate'). Keep the reasoning short. Reply with JSON only: "
                  '{"people": '
                  '[{"name": "...", "gender": "man|woman|boy|girl", "phrases": "1-2 12-13"}]} - every number once.')

        def good(d):
            got = [p for p in (d or {}).get("people") or [] if isinstance(p, dict)]
            return got if sum(len(numbers(p.get("phrases") or "", set(bits))) for p in got) >= 0.8 * len(bits) else None

        saved["people"] = ask(system, head + f"Main cast:\n{people}\n\nStory: {saved['cast']['story']}\n\nSort these "
                              "phrases by person:\n" + "\n".join(line(i) for i in bits), good, "bit parts", 8000) or []
        save()
    songs = between_verses(find_songs(ask, head, people, saved["cast"]["story"], len(ph), saved, save), ph, who)
    who, cast = split_others(who, ph, cast, saved.get("people") or [])
    read = read_over(who, cast, saved["pitch"], prints, songs)
    alone = read_only(who, read, cast, saved["pitch"], set(prints), songs)
    men, women = {}, {}  # id -> age: voices made from a description
    for k in dict.fromkeys(high_men(who, cast, saved["pitch"], songs)
                           + [k for k in alone if any(c["id"] == k and c["gender"] == "man" for c in cast)]):
        c = next(x for x in cast if x["id"] == k)
        ns = [i for i in sorted(who) if who[i] == k and i not in songs]
        longest = sorted(sorted(ns, key=lambda i: ph[i - 1][0]["start"] - ph[i - 1][-1]["end"])[:8])
        pics = [(i, f) for i in longest if (f := frame(args.video, ph[i - 1]))] if seen else []
        there = sorted(women_there(k, who, ph, read, cast), key=lambda x: x not in alone) if k in alone else []
        she = " and ".join(x["name"] for w in there for x in cast if x["id"] == w)  # the reader's own part first
        own = [x for x in cast if x["gender"] == "man" and x["id"] != k and x["id"] not in alone]
        faces = []
        if she and pics:                                              # the men he may be, as they look near his scene
            at = ph[ns[len(ns) // 2] - 1][0]["start"]
            n_near = Counter(who[i] for i in who if abs(ph[i - 1][0]["start"] - at) <= 300)
            for x in sorted(own, key=lambda x: -n_near[x["id"]])[:2]:
                his = sorted((i for i in who if who[i] == x["id"] and i not in songs),
                             key=lambda i: ("mouth open" not in (seen.get(str(i)) or ""), abs(ph[i - 1][0]["start"] - at)))
                faces += [(x["name"], f) for i in his[:2] if (f := frame(args.video, ph[i - 1]))]
        a = ask_voice(request, head, c, [line(i) for i in ns[:60]], pics, saved.setdefault("voices", {}), save,
                      she, "; ".join(f"{x['name']}: {x['looks']}" for x in own if x.get("looks")), faces)
        seen_as = listener([v for n in range(3) if (v := saved["voices"].get(f"{k}/{n}"))], [x["name"] for x in own])
        she = she if (a and a["speaker"] == "woman") or (faces and seen_as) else ""
        if she:                                                       # the camera was on a man who listens to them:
            who.update({i: turn(i, who, ph, there) for i in ns})      # the answers say so, or name him
        elif a and a["speaker"] == "woman":
            cast = [dict(x, name=a["name"] or x["name"], role=a["role"] or x["role"], gender="woman") if x is c else x
                    for x in cast]
        elif (age := man_voice(a, c, k in alone)):
            men[k] = age
        print(f"{c['name']}: a man with a woman's voice - "
              + (f"it is {she}" + (f" ({seen_as} is in the frames and listens)" if seen_as else "") if she else
                 f"it is a woman: {a['name']}" if a and a["speaker"] == "woman" else
                 "the reader speaks for him, he gets a man's voice" if k in men else
                 "a man on screen: the voice is left as it is" if a else "not clear, left as it is"), flush=True)
    alone = read_only(who, read, cast, saved["pitch"], set(prints), songs)
    for k in [k for k in alone if any(c["id"] == k and c["gender"] in ("woman", "girl") for c in cast)][1:]:
        women[k] = age_of(next(x for x in cast if x["id"] == k))     # the first keeps the reader's voice
    if read:
        print(f"a voice-over reader speaks {len(read)} phrases; no voice of their own: "
              + (", ".join(next(x["name"] for x in cast if x["id"] == k) for k in alone) or "nobody"), flush=True)
    stop.set()
    labels = labels_of(who, ph)
    roles = describe(cast, labels)
    for i, u in enumerate(ph, 1):
        for w in u:
            w["speaker_diar"], w["speaker"] = w["speaker"], labels[who[i]]
            w.pop("song", None)
            w.pop("read", None)
            if i in songs:
                w["song"] = True
            elif i in read:
                w["read"] = True
    (D / "roles_log.json").write_text(json.dumps(dict(tries=saved["tries"], cast=saved["cast"]), ensure_ascii=False,
                                                 indent=1))
    (D / "roles.json").write_text(json.dumps(roles, ensure_ascii=False, indent=1))
    tmp = wpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(words, ensure_ascii=False))
    tmp.replace(wpath)
    n = Counter(who.values())
    (D / "line_cast.json").write_text(json.dumps(dict(  # last: its presence means the words are relabelled
        characters=[dict(c, label=labels.get(c["id"]), phrases=n.get(c["id"], 0)) for c in cast],
        story=saved["cast"]["story"], missing=missing, split=split, by_voice=sorted(changed),
        by_ear=sorted(heard), phone_sides=sorted(sides), comma_heads=sorted(heads), songs=sorted(songs),
        read=sorted(read),
        male_voice={labels[k]: age for k, age in men.items() if k in labels},
        female_voice={labels[k]: age for k, age in women.items() if k in labels},
        phrases=[dict(n=i, start=u[0]["start"], end=u[-1]["end"], diar=u[0]["speaker_diar"], label=labels[who[i]],
                      pitch=saved["pitch"][i - 1], lows=saved["lows"][i - 1], look=seen.get(str(i)),
                      text=join.join(w["word"].strip() for w in u))
                 for i, u in enumerate(ph, 1)]), ensure_ascii=False, indent=1))
    part.unlink()
    print(f"{len(ph)} phrases, {len(labels)} characters, {len(missing)} without an answer, "
          f"{len(split)} with different answers ({len(changed)} of them decided by the voice), {len(heard)} given "
          f"to the main character they sound like, {len(songs)} sung (they keep their original sound)")
    for k in sorted(roles):
        c = next(x for x, v in labels.items() if v == k)
        print(f"{k}: {roles[k]}   [{n[c]} phrases]")


if __name__ == "__main__":
    sys.exit(main())
