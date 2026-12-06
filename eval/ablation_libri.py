"""The same comparison on continuous read speech, where a made-up sentence has
no pause to hide in.

python eval/ablation_libri.py ~/Downloads/LibriSpeech/dev-clean-2 [n_clips]

Takes the human transcript of each clip, splices one made-up sentence in at a
random word boundary, and checks it three ways (see ablation.py). Also rechecks
Whisper's real inventions from eval/librispeech/runs.jsonl.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import earwitness.align as align  # noqa: E402
import earwitness.check as ck  # noqa: E402
from ablation import show, unheard_only_by_voice  # noqa: E402
from earwitness.audio import load  # noqa: E402
from librispeech import utterances  # noqa: E402
from score import FAKE, label  # noqa: E402

METHODS = ("forced", "no_letters", "full")


def forced_check(x, text):
    saved = align.SKIP_BASE, align.WILDCARD
    align.SKIP_BASE, align.WILDCARD = 1e9, 1e9
    try:
        return ck.check(x, text)
    finally:
        align.SKIP_BASE, align.WILDCARD = saved


def judge(x, text, tags, out):
    full = ck.check(x, text)
    forced = forced_check(x, text)
    for w, f, tag in zip(full["words"], forced["words"], tags):
        out["full"].append((tag, w["verdict"] == "unheard"))
        out["no_letters"].append((tag, unheard_only_by_voice(w) == "unheard"))
        out["forced"].append((tag, f["verdict"] == "unheard"))


def main():
    root = Path(sys.argv[1]).expanduser()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    rng = random.Random(11)
    clips = list(utterances(root))
    rng.shuffle(clips)

    inj = {k: [] for k in METHODS}
    for uid, path, text in clips[:n]:
        x = load(str(path))
        words = text.lower().split()
        k = rng.randrange(0, len(words) + 1)
        fake = rng.choice(FAKE).lower().rstrip(".").split()
        spliced = " ".join(words[:k] + fake + words[k:])
        tags = ["ok"] * k + ["inserted"] * len(fake) + ["ok"] * (len(words) - k)
        judge(x, spliced, tags, inj)

    real = {k: [] for k in METHODS}
    runs = Path(__file__).parent / "librispeech" / "runs.jsonl"
    for r in map(json.loads, runs.read_text().splitlines()):
        if not r["inventions"]:
            continue
        x = load(str(root / r["file"]))
        _, tags = label(r["whisper"], r["truth"].lower())
        judge(x, r["whisper"], tags, real)

    show(f"Made-up sentence spliced into {n} LibriSpeech clips", inj)
    show("Whisper's real inventions on LibriSpeech", real)


if __name__ == "__main__":
    main()
