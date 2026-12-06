"""Does the detector need its parts? Compares it with simpler ways of doing the same job.

EW_CLIPS=eval/heldout python eval/ablation.py

  whisper_vad   Whisper's own word timestamps, flag a word if the voice
                detector hears nobody there. The obvious approach.
  forced        standard forced alignment: every word must be placed, no
                skip edges or free gaps, same verdict rules.
  no_letters    our alignment and voice check, but ignore letter evidence.
  full          Earwitness as shipped.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import earwitness.align as align  # noqa: E402
import earwitness.check as ck  # noqa: E402
from earwitness.audio import load  # noqa: E402
from earwitness.models import Vad  # noqa: E402
from score import FAKE, label, tally  # noqa: E402

CLIPS = Path(os.environ.get("EW_CLIPS", Path(__file__).parent / "clips"))
MODELS = ["tiny.en", "base.en", "small.en"]


def whisper_words(x, model):
    from faster_whisper import WhisperModel
    if model not in ck._whisper:
        ck._whisper[model] = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = ck._whisper[model].transcribe(x, vad_filter=False, word_timestamps=True)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in s.words if w.word.strip()]


def unheard_only_by_voice(w):
    if w["skipped"]:
        return "unclear" if w.get("spoken_over") else "unheard"
    if w["support"] is None:
        return "unscored"
    return "unheard" if w["speech"] < ck.QUIET else "heard"


def main():
    truth = json.loads((CLIPS / "truth.json").read_text())
    rows = {k: [] for k in ("whisper_vad", "forced", "no_letters", "full")}
    inj = {k: [] for k in ("forced", "no_letters", "full")}
    vad = ck.vad()
    for clip, script in sorted(truth.items()):
        x = load(str(CLIPS / clip))
        vp = vad.probs(x)
        for m in MODELS:
            words = whisper_words(x, m)
            text = " ".join(w for w, _, _ in words)
            _, tags = label(text, script)
            for (w, a, b), tag in zip(words, tags):
                rows["whisper_vad"].append((tag, Vad.at(vp, a, b) < ck.QUIET))

            full = ck.check(x, text)
            for w, tag in zip(full["words"], tags):
                rows["full"].append((tag, w["verdict"] == "unheard"))
                rows["no_letters"].append((tag, unheard_only_by_voice(w) == "unheard"))

            saved = align.SKIP_BASE, align.WILDCARD
            align.SKIP_BASE, align.WILDCARD = 1e9, 1e9
            try:
                forced = ck.check(x, text)
            finally:
                align.SKIP_BASE, align.WILDCARD = saved
            for w, tag in zip(forced["words"], tags):
                rows["forced"].append((tag, w["verdict"] == "unheard"))

        # a made-up sentence spliced into the true script, before each real sentence
        sentences = [t.strip() for t in script.replace(". ", ".|").split("|")]
        for k in range(len(sentences) + 1):
            fake = FAKE[(k + len(clip)) % len(FAKE)]
            text = " ".join(sentences[:k] + [fake] + sentences[k:])
            n0 = sum(len(t.split()) for t in sentences[:k])
            n1 = n0 + len(fake.split())
            full = ck.check(x, text)
            for i, w in enumerate(full["words"]):
                tag = "inserted" if n0 <= i < n1 else "ok"
                inj["full"].append((tag, w["verdict"] == "unheard"))
                inj["no_letters"].append((tag, unheard_only_by_voice(w) == "unheard"))
            align.SKIP_BASE, align.WILDCARD = 1e9, 1e9
            try:
                forced = ck.check(x, text)
            finally:
                align.SKIP_BASE, align.WILDCARD = saved
            for i, w in enumerate(forced["words"]):
                tag = "inserted" if n0 <= i < n1 else "ok"
                inj["forced"].append((tag, w["verdict"] == "unheard"))
        print(clip, flush=True)

    show("Whisper output", rows)
    show("Injected sentence", inj)


def show(title, rows):
    print()
    print(title)
    print(f"{'method':12} {'caught':>8} {'precision':>9} {'recall':>7} {'false flags':>11}")
    for k, v in rows.items():
        t = tally(v)
        print(f"{k:12} {t['tp']:>4}/{t['tp'] + t['fn']:<3} {t['precision']:>9} {t['recall']:>7} "
              f"{t['fp']:>4} ({t['false_flag_rate']:.1%})")


if __name__ == "__main__":
    main()
