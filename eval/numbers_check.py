"""How often does the dose-number check (suggest_numbers in earwitness/terms.py)
fire on real consultations, and is it right? Reruns the check on the stored
PriMock57 and Fareez Whisper transcripts (listener output cached, no Whisper)
and lists every number it questions, with the human transcript around it.

python eval/numbers_check.py            writes eval/numbers.md
"""
import hashlib
import re
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import earwitness.check as ew  # noqa: E402
import real_calls  # noqa: E402
import real_report  # noqa: E402
from earwitness.audio import load  # noqa: E402
from earwitness.terms import UNITS  # noqa: E402
from fareez import Fareez  # noqa: E402


def cached(fn, tag, cache):
    def f(x):
        k = cache / f"{tag}_{hashlib.sha1(x.tobytes()).hexdigest()[:16]}.npy"
        if k.exists():
            return np.load(k)
        v = fn(x)
        cache.mkdir(exist_ok=True)
        np.save(k, v)
        return v
    return f


def main():
    ac, vd = ew.acoustic(), ew.vad()
    raw_lp, raw_vp = ac.log_probs, vd.probs
    md = ["# Dose-number check on real consultations", "", __doc__.split("\n\n")[1].replace("\n", " "), "",
          "| set | recording | model | Whisper wrote | suggested | Whisper's words around it | human transcript nearby |",
          "|---|---|---|---|---|---|---|"]
    n_slots = n_fired = 0
    for data, folder in ((real_calls.Primock, Path("~/Downloads/primock57-full").expanduser()),
                         (Fareez, Path(Fareez.default).expanduser())):
        cache = data.out / "cache"
        ac.log_probs, vd.probs = cached(raw_lp, "lp", cache), cached(raw_vp, "vp", cache)
        rows = [json.loads(l) for l in (data.out / "runs.jsonl").read_text().splitlines()]
        rows = sorted((r for r in rows if r["model"] in ("tiny.en", "base.en")), key=lambda r: r["name"])
        cur = x = None
        for r in rows:
            if r["name"] != cur:
                x, cur = load(str(data.audio(folder, r["name"]))), r["name"]
                turns = data.reference(folder, r["name"])
                ref = " ".join(t["text"] for t in turns)
            c = ew.check(x, r["whisper"] or "(nothing)", second_opinion=False)
            ws = c["words"]
            for k, w in enumerate(ws[:-1]):
                if re.sub(r"[^a-z]", "", ws[k + 1]["word"].lower()) in UNITS:
                    n_slots += 1
                if w.get("suggest_kind") == "number":
                    n_fired += 1
                    around = " ".join(v["word"] for v in ws[max(0, k - 6):k + 6])
                    unit = re.sub(r"[^a-z]", "", ws[k + 1]["word"].lower())
                    hits = [m.start() for m in re.finditer(unit[:5], ref.lower())]
                    near = " / ".join(ref[max(0, h - 60):h + 20] for h in hits[:3])
                    md.append(f"| {data.__name__} | {r['name']} | {r['model']} | {w['word']} {ws[k + 1]['word']} | "
                              f"{w['suggest']} | {around} | {near} |")
                    print(r["name"], r["model"], w["word"], "->", w["suggest"], "|", around, flush=True)
    md[2:2] = [f"Words right before a dose, time or count unit: {n_slots}. The check only looks before dose units. Numbers questioned: {n_fired}.", ""]
    (ROOT / "eval" / "numbers.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
