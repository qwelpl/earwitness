"""Checks the stored Whisper transcripts of real calls again with the current
code, without calling Whisper, and rewrites their rows in runs.jsonl.

python eval/recheck_calls.py [folder] [--set primock|fareez|sbcsae] [--models tiny.en base.en] [--part 0 --of 2]

Listener and voice-detector outputs are cached in eval/primock/cache/ (not in
git), so a second run after an alignment change takes minutes, not hours.
Parts write runs.recheck.<part>.jsonl; run with --merge when all parts are done.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import earwitness.check as ew  # noqa: E402
from earwitness.audio import load  # noqa: E402
from real_calls import CODE, Primock  # noqa: E402

data = Primock


def cached(fn, tag):
    def f(x):
        k = data.out / "cache" / f"{tag}_{hashlib.sha1(x.tobytes()).hexdigest()[:16]}.npy"
        if k.exists():
            return np.load(k)
        v = fn(x)
        np.save(k, v)
        return v
    return f


def recheck(folder, models, part, of, only=None):
    OUT = data.out
    CACHE = OUT / "cache"
    CACHE.mkdir(exist_ok=True)
    ac, vd = ew.acoustic(), ew.vad()
    ac.log_probs, vd.probs = cached(ac.log_probs, "lp"), cached(vd.probs, "vp")
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    names = sorted({r["name"] for r in rows})
    rows = sorted((r for r in rows if r["model"] in models and names.index(r["name"]) % of == part
                   and (not only or r["name"] in only)),
                  key=lambda r: r["name"])
    dest = OUT / f"runs.recheck.{part}.jsonl"
    done = {(d["name"], d["model"]) for d in map(json.loads, dest.read_text().splitlines())} if dest.exists() else set()
    x, cur = None, None
    with dest.open("a") as f:
        for r in rows:
            if (r["name"], r["model"]) in done:
                continue
            if cur != r["name"]:
                x, cur = load(str(data.audio(folder, r["name"]))), r["name"]
            t = time.time()
            # Whisper's segment times guide long alignment, as in the app
            c = ew.check(x, r["whisper"] or "(nothing)", segments=r.get("segments"))
            r.update({"verdicts": "".join(CODE[w["verdict"]] for w in c["words"]),
                      "starts": [w["start"] for w in c["words"]], "ends": [w["end"] for w in c["words"]],
                      "support": [w["support"] for w in c["words"]],
                      "speech": [None if w["speech"] is None else round(w["speech"], 2) for w in c["words"]],
                      "claims": [{k: q[k] for k in ("text", "start", "end", "heard")} for q in c["claims"]]})
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["name"], r["model"], len(c["claims"]), f"{time.time() - t:.0f}s", flush=True)


def merge():
    OUT = data.out
    new = {}
    for p in sorted(OUT.glob("runs.recheck.*.jsonl")):
        for d in map(json.loads, p.read_text().splitlines()):
            new[(d["name"], d["model"])] = d
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    rows = [new.get((r["name"], r["model"]), r) for r in rows]
    (OUT / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for p in OUT.glob("runs.recheck.*.jsonl"):
        p.unlink()
    print(f"replaced {len(new)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--set", choices=["primock", "fareez", "sbcsae"], default="primock")
    ap.add_argument("--models", nargs="*", default=["tiny.en", "base.en"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--names", nargs="*", help="only these recordings")
    a = ap.parse_args()
    if a.set == "fareez":
        from fareez import Fareez as data
    elif a.set == "sbcsae":
        from sbcsae import Sbcsae as data
    folder = Path(a.folder or data.default).expanduser()
    if a.merge:
        merge()
    else:
        recheck(folder, a.models, a.part, a.of, a.names)
