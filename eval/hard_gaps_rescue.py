"""Does the second opinion's rescue (earwitness/crosscheck.py rescue()) un-strike
any invented words? Runs it over every hard-gaps transcript Earwitness flagged
anything in, rebuilding the audio, and counts what it unstrikes.

python eval/hard_gaps_rescue.py          resumable, writes eval/hard_gaps/rescue.jsonl
python eval/hard_gaps_rescue.py --report
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import hard_gaps as hg  # noqa: E402
from earwitness import crosscheck as cc  # noqa: E402
from earwitness.text import tokenize  # noqa: E402

import os  # noqa: E402

# EARWITNESS_SECOND_TAG=_ctc with EARWITNESS_PARAKEET pointing at the FastConformer model
OUT = hg.OUT / f"rescue{os.environ.get('EARWITNESS_SECOND_TAG', '')}.jsonl"


def invented(t):
    return t == "inserted" or t.startswith("dup:")


def run():
    rows, grp = hg.load_rows(), hg.groups()
    done = {(d["k"], d["cond"], d["model"]) for d in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    cur, x = None, None
    with OUT.open("a") as f:
        for r in rows:
            if (r["k"], r["cond"], r["model"]) in done or not any(r["flags"]):
                continue
            if cur != (r["k"], r["cond"]):
                x, _ = hg.build(grp[r["k"]], r["k"], r["cond"])
                cur = (r["k"], r["cond"])
            ws = [{"word": w, "verdict": v, "start": a, "end": b}
                  for w, v, a, b in zip(tokenize(r["said"]), r["verdicts"], r["starts"], r["ends"])]
            saved = cc.rescue(ws, x)
            f.write(json.dumps({"k": r["k"], "cond": r["cond"], "model": r["model"], "saved": saved}) + "\n")
            f.flush()
            print(r["item"], r["model"], len(saved), flush=True)


def report():
    saved = {(d["k"], d["cond"], d["model"]): d["saved"] for d in map(json.loads, OUT.read_text().splitlines())}
    for version in ("gaps", "control"):
        real = inv = real_after = inv_after = 0
        for r in hg.load_rows():
            if (r["cond"] == "control") != (version == "control"):
                continue
            s = set(saved.get((r["k"], r["cond"], r["model"]), []))
            for j, (fl, t) in enumerate(zip(r["flags"], r["tags"])):
                if not fl:
                    continue
                if invented(t):
                    inv += 1
                    inv_after += j not in s
                else:
                    real += 1
                    real_after += j not in s
        print(f"{version}: invented words struck {inv} -> {inv_after}, real words struck {real} -> {real_after}")


if __name__ == "__main__":
    report() if sys.argv[1:] == ["--report"] else run()
