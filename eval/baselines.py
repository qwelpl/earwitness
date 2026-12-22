"""Simpler ways to catch Whisper's inventions, scored the same way as Earwitness.

The obvious alternative to Earwitness is to run a second speech recognizer over the
whole recording and strike every Whisper word it didn't also write. This does that
with the same second model the FRONTIER demo uses (FastConformer CTC), on the 42
held-out PriMock57 consultations, and scores the struck words with real_report.py
exactly as eval/heldout_calls.py scores Earwitness. Two versions: strike every
unmatched word, or only runs of 3 or more unmatched words (the size of a passage).

python eval/baselines.py
"""
import contextlib
import difflib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]

import real_calls  # noqa: E402
import real_report  # noqa: E402
from earwitness.audio import SR, load  # noqa: E402
from earwitness.text import tokenize  # noqa: E402

SRC = real_calls.OUT
DAYS = ("day2", "day3", "day4", "day5")
CACHE = SRC / "cache" / "fastconformer_full.json"
CHUNK = 20


def heard_all(folder, names):
    """The second model's transcript of each whole recording, 20 s at a time."""
    from earwitness.crosscheck import recognizer
    done = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rec = None
    for n in names:
        if n in done:
            continue
        rec = rec or recognizer()
        x = load(str(real_calls.Primock.audio(folder, n)))
        parts = []
        for a in range(0, len(x), CHUNK * SR):
            s = rec.create_stream()
            s.accept_waveform(SR, x[a:a + CHUNK * SR])
            rec.decode_stream(s)
            parts.append(s.result.text)
        done[n] = " ".join(parts)
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(done))
        print(n, len(done[n].split()), "words", flush=True)
    return done


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def diff_verdicts(whisper, heard, least):
    hyp = [norm(w) for w in tokenize(whisper)]
    ref = [norm(w) for w in heard.split()]
    out = ["h"] * len(hyp)
    for op, i, j, _, _ in difflib.SequenceMatcher(None, hyp, ref, autojunk=False).get_opcodes():
        if op in ("replace", "delete") and j - i >= least:
            out[i:j] = ["x"] * (j - i)
    return "".join(out)


def score(rows, folder):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        for f in ("manual.json", "floor.json"):
            shutil.copy(SRC / f, out / f)
        (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        class Held(real_calls.Primock):
            pass
        Held.out = out
        real_report.SECOND = False
        keep_settle = real_report.resettle
        real_report.resettle = lambda text, verdicts, *a: verdicts
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                real_report.report(Held, folder)
        finally:
            real_report.resettle = keep_settle
        md = sorted(out.glob("REPORT*.md"))[-1].read_text().splitlines()
    keep = []
    for i, l in enumerate(md):
        if l.startswith("| model | hallucinated passages"):
            keep += md[i:i + 3]
        if "events caught" in l and "tiny" in l:
            keep.append(l)
    return keep


def main(folder):
    rows = [json.loads(l) for l in (SRC / "runs.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["name"].startswith(DAYS) and r["model"] == "tiny.en"]
    heard = heard_all(folder, [r["name"] for r in rows])
    md = ["# A second recognizer alone, on the held-out consultations", "",
          __doc__.split("\n\n")[1].replace("\n", " "), "",
          "Compare with eval/primock/HELDOUT.md (Whisper tiny.en, same 42 consultations). "
          "Earwitness alone catches 6 of the 10 invented passages at 7 false alarms an hour, "
          "and with the second opinion 9 of 10 at 6 an hour.", ""]
    for title, least in [("Strike every Whisper word the second model didn't write", 1),
                         ("Strike only runs of 3 or more such words", 3)]:
        new = [{**r, "verdicts": diff_verdicts(r["whisper"], heard[r["name"]], least)} for r in rows]
        md += [f"## {title}", ""] + score(new, folder) + [""]
    (SRC / "BASELINES.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/primock57-full").expanduser())
