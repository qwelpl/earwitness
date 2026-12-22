"""Runs the second-opinion check (earwitness/crosscheck.py) over the stored
PriMock57 transcripts, so real_report.py can score it.

python eval/crosscheck_calls.py [folder] [--set primock|fareez|sbcsae]

For every whole sentence Whisper wrote twice or more in a row, Parakeet listens
to that stretch of the recording, and it listens again around every run of
struck words to rescue the ones it plainly hears. What it hears is cached in
eval/primock/second_opinion_heard.jsonl; the positions struck go to
eval/primock/second_opinion.jsonl. Resumable.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from earwitness import crosscheck as cc  # noqa: E402
from earwitness.audio import load  # noqa: E402
from earwitness.check import resettle  # noqa: E402
from earwitness.text import tokenize  # noqa: E402
from real_calls import CODE, MODELS, Primock  # noqa: E402

NAME = {v: k for k, v in CODE.items()}
# EARWITNESS_SECOND_TAG names the files when the second recognizer isn't Parakeet
TAG = os.environ.get("EARWITNESS_SECOND_TAG", "")


def words_of(r):
    verdicts = resettle(r["whisper"], [NAME[c] for c in r["verdicts"]], r["speech"], r["starts"], r["ends"])
    return [{"word": w, "verdict": v, "start": a, "end": b}
            for w, v, a, b in zip(tokenize(r["whisper"]), verdicts, r["starts"], r["ends"])]


def main(folder, data=Primock):
    OUT = data.out
    tag = TAG
    cache_path, out_path = OUT / f"second_opinion{tag}_heard.jsonl", OUT / f"second_opinion{tag}.jsonl"
    cache = {}
    if cache_path.exists():
        for d in map(json.loads, cache_path.read_text().splitlines()):
            cache[(d["name"], d["a"], d["b"])] = d["heard"]
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["model"] in MODELS and len(tokenize(r["whisper"])) == len(r["verdicts"])]
    rows.sort(key=lambda r: r["name"])
    audio, results = {}, []
    with cache_path.open("a") as cf:
        for r in rows:
            def heard(a, b, r=r):
                key = (r["name"], round(a, 2), round(b, 2))
                if key not in cache:
                    if r["name"] not in audio:
                        audio.clear()
                        audio[r["name"]] = load(str(data.audio(folder, r["name"])))
                    cache[key] = cc.listen(audio[r["name"]], a, b)
                    cf.write(json.dumps({"name": key[0], "a": key[1], "b": key[2], "heard": cache[key]}) + "\n")
                    cf.flush()
                return cache[key]
            ws = words_of(r)
            struck = cc.crosscheck(ws, None, heard_text=heard)
            saved = cc.rescue(ws, None, heard_text=heard, keep=set(struck))
            results.append({"name": r["name"], "model": r["model"], "struck": struck, "rescued": saved})
            print(r["name"], r["model"], len(struck), len(saved), flush=True)
    out_path.write_text("".join(json.dumps(d) + "\n" for d in results))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--set", choices=["primock", "fareez", "sbcsae"], default="primock")
    a = ap.parse_args()
    data = Primock
    if a.set == "fareez":
        from fareez import Fareez as data
    elif a.set == "sbcsae":
        from sbcsae import Sbcsae as data
    main(Path(a.folder or data.default).expanduser(), data)
