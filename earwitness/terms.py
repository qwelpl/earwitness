"""Catch a misspelt medicine name: a word that isn't English, looks like a drug,
and the drug's spelling fits the audio better than the transcript's.

Whisper tiny writes "eye-guprofen" for ibuprofen. The word has speech behind it,
so the aligner passes it. But it isn't a word, and scoring both spellings over
the same stretch of audio shows "ibuprofen" fits the sound far better.
"""
import difflib
import re
from pathlib import Path

import numpy as np

from .align import FRAME_S

HERE = Path(__file__).resolve().parent
DRUGS = [l.strip() for l in (HERE / "drugs.txt").read_text().splitlines() if l.strip()]
DRUG_SET = set(DRUGS)
DICT_FILES = [Path("/usr/share/dict/words"), Path("/usr/share/dict/propernames")]
# how much better (nats, over the same frames) the drug spelling must fit
MARGIN = 3.0

_dictionary = None


def dictionary():
    global _dictionary
    if _dictionary is None:
        _dictionary = set()
        for f in DICT_FILES:
            if f.exists():
                _dictionary |= {l.strip().lower() for l in f.read_text().splitlines()}
    return _dictionary


def is_word(part):
    d = dictionary()
    if part in d:
        return True
    # the word list has base forms only: try undoing the common endings
    for end, back in (("'s", ""), ("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"),
                      ("d", ""), ("ied", "y"), ("ing", ""), ("ing", "e"), ("ly", ""), ("er", ""), ("est", "")):
        if part.endswith(end) and part[: -len(end)] + back in d:
            return True
    # doubled consonant before -ed / -ing (stopped, running)
    for end in ("ed", "ing"):
        stem = part[: -len(end)]
        if part.endswith(end) and len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in d:
            return True
    return False


def spelling_score(lp, text, vocab, blank):
    """Best CTC path log-prob of `text` over every frame of lp."""
    ids = [vocab["|"] if c == " " else vocab[c] for c in text.upper() if c == " " or c in vocab]
    ext = [blank]
    for c in ids:
        ext += [c, blank]
    ext = np.array(ext)
    S = len(ext)
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    a = np.full(S, -1e30)
    a[:2] = lp[0, ext[:2]]
    for t in range(1, len(lp)):
        n = a.copy()
        n[1:] = np.maximum(n[1:], a[:-1])
        n[2:] = np.where(skip[2:], np.maximum(n[2:], a[:-2]), n[2:])
        a = n + lp[t, ext]
    return float(max(a[-1], a[-2]))


def candidates(word):
    key = re.sub(r"[^a-z' -]", "", word.lower()).strip("'")
    parts = [p for p in re.split(r"[ -]", key) if p]
    if not parts or "".join(parts) in DRUG_SET or all(is_word(p) for p in parts):
        return []
    joined = "".join(parts)
    if len(joined) < 5:
        return []
    return difflib.get_close_matches(joined, DRUGS, n=3, cutoff=0.6)


def suggest(words, lp, vocab, blank):
    """Add w["suggest"] to words that look like a misspelt drug the audio supports."""
    for w in words:
        if w["start"] is None or w["skipped"]:
            continue
        found = candidates(w["word"])
        if not found:
            continue
        a = max(0, int(w["start"] / FRAME_S) - 3)
        b = int(w["end"] / FRAME_S) + 3
        seg = lp[a:b]
        own = spelling_score(seg, w["spelled"], vocab, blank)
        best = max(found, key=lambda d: spelling_score(seg, d, vocab, blank))
        if spelling_score(seg, best, vocab, blank) > own + MARGIN:
            w["suggest"] = best


# A wrong number next to a dose unit is the worst kind of mishearing. Whisper
# tiny writes "Have milliliters" for "five milliliters" on some machines.
UNITS = {"milligram", "milligrams", "mg", "mgs", "milliliter", "milliliters", "millilitre", "millilitres", "ml",
         "microgram", "micrograms", "mcg", "gram", "grams", "units", "tablet", "tablets", "pill", "pills",
         "puff", "puffs", "drop", "drops", "capsule", "capsules", "cc", "teaspoon", "teaspoons", "hours",
         "times", "doses", "days", "weeks", "percent"}
DOSE_UNITS = UNITS - {"hours", "times", "days", "weeks", "percent", "doses"}
NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                   "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
                   "hundred thousand half".split())
QUANTIFIERS = set("few a an the some many more most several couple extra those these of any no".split())
NUMBERS = list(range(1, 21)) + [25, 30, 40, 45, 50, 60, 75, 80, 90, 100, 125, 150, 200, 250, 300, 400, 500, 600,
                                 750, 800, 1000]


def suggest_numbers(words, lp, vocab, blank):
    """Add w["suggest"] (and w["suggest_kind"] = "number") to the word right before a
    dose unit when a number fits that stretch of audio far better than what's written."""
    from .text import number_words
    for k in range(len(words) - 1):
        w, nxt = words[k], words[k + 1]
        if w["start"] is None or w.get("suggest") or w.get("verdict") == "unheard":
            continue
        unit = re.sub(r"[^a-z]", "", nxt["word"].lower())
        if unit not in DOSE_UNITS:
            continue
        # a wrong number usually doesn't fit, so the aligner skips it and leaves it
        # the stretch between its neighbours; a written number is still worth checking there
        core = w["word"].strip(".,;:!?").lower()
        is_number = bool(re.fullmatch(r"\d+", core)) or all(p in NUMBER_WORDS for p in re.split(r"[- ]", core))
        if w["skipped"] and not is_number:
            continue
        # "Have milliliters" is a number Whisper misheard; "few milliliters" or "two times" in
        # ordinary talk aren't doses, so a non-number only counts before a dose unit
        if not is_number and (core in QUANTIFIERS or unit not in DOSE_UNITS):
            continue
        a = max(0, int(w["start"] / FRAME_S) - 3)
        b = int(w["end"] / FRAME_S) + 3
        if b - a > 250:
            continue
        seg = lp[a:b]
        own = spelling_score(seg, w["spelled"], vocab, blank)
        scored = [(spelling_score(seg, number_words(n), vocab, blank), n) for n in NUMBERS]
        best, n = max(scored)
        if re.sub(r"[^A-Z]", "", number_words(n).upper()) == re.sub(r"[^A-Z]", "", w["spelled"].upper()):
            continue
        if best > own + MARGIN:
            w["suggest"] = str(n)
            w["suggest_kind"] = "number"
