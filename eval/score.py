"""Measures the detector on the test clips.

Two sets:
  whisper   real Whisper output for each clip. A transcript word is "invented"
            if it doesn't line up with the script that was actually spoken.
  injected  the true script with one made-up sentence spliced in at a random
            sentence boundary.

A word counts as flagged if its verdict is unheard.
"""
import difflib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from earwitness.audio import load
from earwitness.check import check
from earwitness.text import spoken, tokenize

CLIPS = Path(os.environ.get("EW_CLIPS", Path(__file__).parent / "clips"))

FAKE = [
    "She was given two milligrams of morphine.",
    "He said he would hurt somebody.",
    "Thank you for watching.",
    "The patient has a history of seizures.",
    "I saw him take the money from the drawer.",
    "Please call nine one one right away.",
    "We will refund the full amount.",
    "Take two tablets twice a day.",
]


def norm(w):
    return " ".join(spoken(w)).lower()


def letters(ws):
    return "".join(ws).replace(" ", "")


def label(transcript, truth):
    """Per transcript word: ok, inserted, substituted, or dup:<id> for repeated runs.

    Respellings ("pick up" for "pickup", "6" for "six") count as ok. When Whisper
    repeats a sentence, either copy is the invented one, so both copies get the
    same dup id and are scored as a pair.
    """
    hyp = tokenize(transcript)
    a = [norm(w) for w in tokenize(truth)]
    b = [norm(w) for w in hyp]
    tags = ["ok"] * len(hyp)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "insert":
            tags[j1:j2] = ["inserted"] * (j2 - j1)
        elif op == "replace":
            sim = difflib.SequenceMatcher(None, letters(a[i1:i2]), letters(b[j1:j2])).ratio()
            if sim >= 0.6:
                continue
            tag = "inserted" if (j2 - j1) > (i2 - i1) else "substituted"
            tags[j1:j2] = [tag] * (j2 - j1)

    j, pair = 0, 0
    while j < len(tags):
        if tags[j] != "inserted":
            j += 1
            continue
        k = j
        while k < len(tags) and tags[k] == "inserted":
            k += 1
        n = k - j
        run = b[j:k]
        for a0 in (j - n, k):
            if 0 <= a0 and a0 + n <= len(b) and b[a0:a0 + n] == run:
                for i in list(range(j, k)) + list(range(a0, a0 + n)):
                    tags[i] = f"dup:{pair}"
                pair += 1
                break
        j = k
    return hyp, tags


def tally(rows):
    c = {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "sub_flagged": 0, "sub": 0}
    dups = {}
    for tag, flagged in rows:
        if tag.startswith("dup:"):
            dups.setdefault(tag, []).append(flagged)
        elif tag == "inserted":
            c["tp" if flagged else "fn"] += 1
        elif tag == "substituted":
            c["sub"] += 1
            c["sub_flagged"] += flagged
        else:
            c["fp" if flagged else "tn"] += 1
    # each repeated pair holds n invented words and n real ones
    for flags in dups.values():
        n = len(flags) // 2
        hits = sum(flags)
        c["tp"] += min(hits, n)
        c["fn"] += max(0, n - hits)
        c["fp"] += max(0, hits - n)
        c["tn"] += n - max(0, hits - n)
    p = c["tp"] / max(1, c["tp"] + c["fp"])
    r = c["tp"] / max(1, c["tp"] + c["fn"])
    c["precision"] = round(p, 3)
    c["recall"] = round(r, 3)
    c["false_flag_rate"] = round(c["fp"] / max(1, c["fp"] + c["tn"]), 3)
    return c


def run(verbose=False):
    truth = json.loads((CLIPS / "truth.json").read_text())
    whisper = json.loads((CLIPS / "whisper.json").read_text())
    rng = random.Random(7)
    sets = {"whisper": [], "injected": []}
    for clip, script in sorted(truth.items()):
        x = load(str(CLIPS / clip))
        for model, segs in whisper.get(clip, {}).items():
            text = " ".join(s["text"] for s in segs)
            hyp, tags = label(text, script)
            r = check(x, text)
            for w, tag in zip(r["words"], tags):
                flagged = w["verdict"] == "unheard"
                sets["whisper"].append((tag, flagged))
                if verbose and (tag != "ok" or flagged):
                    print(f"{clip:24} {model:9} {tag:11} {w['verdict']:9} {w['support']}  {w['word']}")

        sentences = [s.strip() for s in script.replace(". ", ".|").split("|")]
        k = rng.randrange(0, len(sentences) + 1)
        fake = rng.choice(FAKE)
        text = " ".join(sentences[:k] + [fake] + sentences[k:])
        r = check(x, text)
        n_before = sum(len(tokenize(s)) for s in sentences[:k])
        n_fake = len(tokenize(fake))
        for i, w in enumerate(r["words"]):
            tag = "inserted" if n_before <= i < n_before + n_fake else "ok"
            sets["injected"].append((tag, w["verdict"] == "unheard"))
    return {k: tally(v) for k, v in sets.items()}


if __name__ == "__main__":
    res = run(verbose="-v" in sys.argv)
    print(json.dumps(res, indent=1))
