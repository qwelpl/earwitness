"""Builds the reading test's excerpts (eval/study/page/items.json) from the held-out
PriMock57 consultations, Whisper tiny, with the FRONTIER demo's settings
(FastConformer second opinion).

Each excerpt is a stretch of the transcript cut at sentence ends. Sentences with
3 or more invented words in a row (by the same labels as eval/primock/HELDOUT.md)
are the ones a reader should catch. Earwitness's marks are its real output on
that consultation, misses and false alarms included. Two excerpts have nothing
invented in them.

python eval/study/build.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import real_calls  # noqa: E402
import real_report  # noqa: E402
from earwitness.check import resettle  # noqa: E402
from earwitness.text import tokenize  # noqa: E402

FOLDER = Path("~/Downloads/primock57-full").expanduser()
OUT = ROOT / "eval" / "study" / "page" / "items.json"
DAYS = ("day2", "day3", "day4", "day5")
WORDS = 90  # about how long each excerpt is


def sentences(hyp):
    out, start = [], 0
    for i, w in enumerate(hyp):
        if w.rstrip().endswith((".", "?", "!")):
            out.append((start, i + 1))
            start = i + 1
    if start < len(hyp):
        out.append((start, len(hyp)))
    return out


def main():
    base = real_calls.OUT
    rows = [json.loads(l) for l in (base / "runs.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["model"] == "tiny.en" and r["name"].startswith(DAYS)]
    second = {d["name"]: d for d in map(json.loads, (base / "second_opinion_ctc.jsonl").read_text().splitlines())
              if d["model"] == "tiny.en"}
    manual = json.loads((base / "manual.json").read_text())
    name = {v: k for k, v in real_calls.CODE.items()}
    picked, plain = [], []
    for r in sorted(rows, key=lambda r: r["name"]):
        verdicts = resettle(r["whisper"], [name[c] for c in r["verdicts"]], r["speech"], r["starts"], r["ends"])
        for j in second.get(r["name"], {}).get("struck", []):
            verdicts[j] = "unheard"
        for j in second.get(r["name"], {}).get("rescued", []):
            verdicts[j] = "unclear"
        turns = real_calls.reference(FOLDER, r["name"])
        hyp, tags, _, _ = real_report.label_row(r, turns)
        bad = [False] * len(hyp)
        for j, k, n in real_report.passages(hyp, tags):
            d = manual.get(f"{r['name']} {r['model']} {j}")
            if n >= 3 and (d is None or d["verdict"] == "hallucination"):
                for i in range(j, k):
                    bad[i] = True
        sents = sentences(hyp)

        def excerpt(centre):
            a = b = centre
            while sum(e - s for s, e in sents[a:b + 1]) < WORDS and (a > 0 or b < len(sents) - 1):
                if a > 0:
                    a -= 1
                if sum(e - s for s, e in sents[a:b + 1]) < WORDS and b < len(sents) - 1:
                    b += 1
            out = []
            for s, e in sents[a:b + 1]:
                out.append({"words": hyp[s:e], "struck": [verdicts[i] == "unheard" for i in range(s, e)],
                            "invented": sum(bad[s:e]) >= 3 or (sum(bad[s:e]) > 0 and sum(bad[s:e]) == e - s)})
            # Whisper wrote a sentence twice and the labels call one copy invented.
            # Which copy is arbitrary, so if Earwitness struck the other one, they swap.
            for x in out:
                if x["invented"] and not any(x["struck"]):
                    for y in out:
                        if y is not x and not y["invented"] and any(y["struck"]) and \
                                [w.lower() for w in y["words"]] == [w.lower() for w in x["words"]]:
                            x["invented"], y["invented"] = False, True
                            break
            # one passage made of several short sentences ("Yeah. Yeah. Yeah.") is one thing to find
            merged = []
            for x in out:
                if merged and x["invented"] and merged[-1]["invented"]:
                    merged[-1]["words"] += x["words"]
                    merged[-1]["struck"] += x["struck"]
                else:
                    merged.append(x)
            return merged

        hit = [k for k, (s, e) in enumerate(sents) if any(bad[s:e])]
        if hit:
            picked.append({"source": r["name"], "sentences": excerpt(hit[0])})
        else:
            plain.append((r["name"], sents, excerpt))
    rng = random.Random(22)
    for nm, sents, excerpt in rng.sample(plain, 2):
        picked.append({"source": nm, "sentences": excerpt(rng.randrange(5, len(sents) - 5))})
    rng.shuffle(picked)
    for i, it in enumerate(picked):
        it["id"] = f"t{i + 1}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(picked, indent=1))
    for it in picked:
        inv = sum(s["invented"] for s in it["sentences"])
        st = sum(any(s["struck"]) for s in it["sentences"])
        caught = sum(s["invented"] and any(s["struck"]) for s in it["sentences"])
        print(it["id"], it["source"], len(it["sentences"]), "sentences,", inv, "invented,", st, "struck,", caught, "both")


if __name__ == "__main__":
    main()
