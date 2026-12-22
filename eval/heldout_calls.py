"""PriMock57 results on the consultations held out from tuning.

Everything that was tuned on real conversation (settle(), repeats(), doubles(),
the long-recording anchors, the second opinion's rescue) was looked at on day 1
only. Days 2 to 5, 42 consultations and 6.2 hours, were only ever scored. This
reruns real_report.py on those days three ways and writes eval/primock/HELDOUT.md.

python eval/heldout_calls.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]

import real_calls  # noqa: E402
import real_report  # noqa: E402

SRC = real_calls.OUT
DAYS = ("day2", "day3", "day4", "day5")
WAYS = [("Earwitness alone (the main demo)", "", False),
        ("with FastConformer CTC as second opinion (the FRONTIER demo)", "_ctc", True),
        ("with Parakeet TDT 0.6B as second opinion", "", True)]


def run(tag, second, folder):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        for f in ("manual.json", "floor.json"):
            shutil.copy(SRC / f, out / f)
        for f in ("runs.jsonl", f"second_opinion{tag}.jsonl"):
            rows = [l for l in (SRC / f).read_text().splitlines() if json.loads(l)["name"].startswith(DAYS)]
            (out / f).write_text("\n".join(rows) + "\n")

        class Held(real_calls.Primock):
            pass
        Held.out = out
        os.environ["EARWITNESS_SECOND_TAG"] = tag
        real_report.SECOND = second
        with contextlib.redirect_stdout(io.StringIO()):
            real_report.report(Held, folder)
        md = sorted(out.glob("REPORT*.md"))[-1].read_text().splitlines()
    keep = []
    for i, l in enumerate(md):
        if l.startswith("| model | hallucinated passages"):
            keep += md[i:i + 4]
        if "events caught" in l:
            keep.append(l)
    return keep


def main(folder):
    md = ["# PriMock57, held-out consultations", "", __doc__.split("\n\n")[1].replace("\n", " "), "",
          "Columns as in REPORT.md: a passage is 3 or more invented words in a row; *false alarms* are "
          "runs of struck words the human transcript confirms were said.", ""]
    for name, tag, second in WAYS:
        md += [f"## {name}", ""] + run(tag, second, folder) + [""]
    (SRC / "HELDOUT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "~/Downloads/primock57-full").expanduser())
