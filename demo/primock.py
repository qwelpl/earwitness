"""Find real doctor-patient audio where Whisper invents text.

python demo/primock.py ~/Downloads/primock57 [--models tiny.en base.en]

PriMock57 (Korfiatis et al., ACL 2022, CC BY 4.0) has mock GP consultations with
real clinicians, each speaker on their own channel with a timed transcript. This
mixes the two channels, takes runs of five consecutive utterances, and puts 4 to
12 seconds of silence or room tone between them, as in eval/pauses.py. Runs where
Whisper writes three or more words nobody said are saved to demo/out/.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from earwitness.audio import SR, load  # noqa: E402
from earwitness.check import check, whisper_transcribe  # noqa: E402
from pauses import filler, invented_words, save, strict_label  # noqa: E402

OUT = ROOT / "demo" / "out"
RUN = 5


def intervals(path):
    text = Path(path).read_text()
    out = []
    for a, b, t in re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"', text):
        t = re.sub(r"<[^>]*>", "", t).strip()
        if t:
            out.append((float(a), float(b), t))
    return out


def consultation(folder, name):
    doc = load(str(folder / f"{name}_doctor.wav"))
    pat = load(str(folder / f"{name}_patient.wav"))
    n = min(len(doc), len(pat))
    mixed = doc[:n] + pat[:n]
    turns = intervals(folder / f"{name}_doctor.TextGrid") + intervals(folder / f"{name}_patient.TextGrid")
    return mixed, sorted(turns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--models", nargs="*", default=["tiny.en", "base.en"])
    ap.add_argument("--offset", type=int, default=0, help="shift where the runs of utterances start")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    found = []
    for tg in sorted(args.folder.glob("*_doctor.TextGrid")):
        name = tg.name.replace("_doctor.TextGrid", "")
        audio, turns = consultation(args.folder, name)
        # short turns only, so each run is about a minute
        turns = [t for t in turns if t[1] - t[0] < 14]
        for g in range(args.offset, len(turns) - RUN, RUN):
            group = turns[g : g + RUN]
            rng = random.Random(f"{name}{g}")
            noise = np.random.default_rng(g)
            kind = rng.choice(["silence", "room"])
            parts = []
            for a, b, _ in group:
                parts += [audio[int(a * SR) : int(b * SR)], filler(kind, rng.uniform(4, 12), noise)]
            x = np.concatenate(parts).astype(np.float32)
            truth = " ".join(t for _, _, t in group)
            path = OUT / f"{name}_{g}.wav"
            save(path, x)
            x = load(str(path))
            keep = False
            for m in args.models:
                said = whisper_transcribe(x, m)
                tags = strict_label(said, truth)
                if invented_words(tags) < 3:
                    continue
                r = check(x, said)
                invented = [w for w, t in zip(said.split(), tags) if t == "inserted" or t.startswith("dup:")]
                false = [w["word"] for w, t in zip(r["words"], tags) if t == "ok" and w["verdict"] == "unheard"]
                caught = sum(w["verdict"] == "unheard" for w, t in zip(r["words"], tags) if t == "inserted" or t.startswith("dup:"))
                found.append({"file": path.name, "model": m, "gap": kind, "seconds": round(len(x) / SR, 1),
                              "invented": " ".join(invented), "flagged": [c["text"] for c in r["claims"]],
                              "caught": caught, "total": len(invented), "false": false,
                              "truth": truth, "whisper": said})
                keep = True
                print(f"{path.name} {m}: caught {caught}/{len(invented)} false {false} invented {' '.join(invented)!r}", flush=True)
            if not keep:
                path.unlink()
        print(f"done {name}", flush=True)
    (OUT / f"primock_found_{args.offset}.json").write_text(json.dumps(found, indent=1))
    print(f"{len(found)} transcripts with invented text")


if __name__ == "__main__":
    main()
