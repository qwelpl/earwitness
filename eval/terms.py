"""How often the drug-name check suggests a medicine where none was said.

python eval/terms.py

LibriSpeech has no medicine names, so any suggestion here is a false alarm.
Only transcripts with at least one word that could match a drug are checked
(the rest can't produce a suggestion at all).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from earwitness.audio import load  # noqa: E402
from earwitness.check import check  # noqa: E402
from earwitness.terms import candidates  # noqa: E402

LIBRI = Path.home() / "Downloads" / "LibriSpeech" / "dev-clean-2"


def main():
    rows = [json.loads(l) for l in (ROOT / "eval" / "librispeech" / "runs.jsonl").read_text().splitlines()]
    total = len(rows)
    words = sum(len(r["whisper"].split()) for r in rows)
    todo = [r for r in rows if any(candidates(w) for w in r["whisper"].split())]
    cands = sum(1 for r in todo for w in r["whisper"].split() if candidates(w))
    false = []
    for k, r in enumerate(todo):
        out = check(load(str(LIBRI / r["file"])), r["whisper"])
        for w in out["words"]:
            if w.get("suggest"):
                false.append((r["file"], r["model"], w["word"], w["suggest"]))
                print("suggested:", r["model"], w["word"], "->", w["suggest"], flush=True)
        print(f"{k + 1}/{len(todo)}", flush=True)
    print(f"\n{total} transcripts, {words} words. {len(todo)} transcripts had {cands} words "
          f"close to a drug name; {len(false)} got a drug suggested.")


if __name__ == "__main__":
    main()
