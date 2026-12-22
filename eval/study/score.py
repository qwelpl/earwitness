"""Scores the reading test (web/study). Put each code people sent back on its own
line in eval/study/codes.txt, then run python eval/study/score.py.

For each person, the same reader is compared with and without Earwitness's marks
(the half that gets marks is random), so differences between readers cancel out.
"""
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ITEMS = {it["id"]: it for it in json.loads((HERE.parent.parent / "web" / "study" / "items.json").read_text())}


def read(line):
    line = line.strip()
    if not line.startswith("EW1:"):
        return None
    return json.loads(base64.b64decode(line[4:]))


def main(path):
    people = [r for r in map(read, Path(path).read_text().splitlines()) if r]
    total = {0: [0, 0, 0, 0, 0], 1: [0, 0, 0, 0, 0]}
    print(f"{len(people)} people\n")
    print("person  experience  plain: caught / wrong picks / min   marked: caught / wrong picks / min")
    for n, r in enumerate(people, 1):
        t = {0: [0, 0, 0, 0, 0], 1: [0, 0, 0, 0, 0]}
        for pid, marked, picked, secs in r["plan"]:
            picked = set(picked)
            for k, s in enumerate(ITEMS[pid]["sentences"]):
                if s["invented"]:
                    t[marked][1] += 1
                    t[marked][0] += k in picked
                else:
                    t[marked][3] += 1
                    t[marked][2] += k in picked
            t[marked][4] += secs
        for m in (0, 1):
            total[m] = [a + b for a, b in zip(total[m], t[m])]
        cell = lambda x: f"{x[0]}/{x[1]} caught, {x[2]} wrong, {x[4] / 60:.1f} min"  # noqa: E731
        print(f"{n:>6}  {r['exp']:<10}  {cell(t[0]):<34}  {cell(t[1])}")
    print()
    for m, name in ((0, "plain"), (1, "with Earwitness")):
        x = total[m]
        print(f"{name:<16} caught {x[0]}/{x[1]} ({x[0] / max(1, x[1]):.0%}) of made-up sentences, "
              f"picked {x[2]} of {x[3]} real sentences ({x[2] / max(1, x[3]):.1%}), "
              f"{x[4] / 60 / max(1, len(people)):.1f} min each")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "codes.txt")
