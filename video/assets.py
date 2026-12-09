"""Real data for the animated scenes, written to video/assets/data.js.

python video/assets.py

- the stroke patient sample: waveform, voice track, Whisper base's words with
  Earwitness's verdicts and times
- the end of that clip as the aligner sees it: letter probabilities from
  wav2vec2 and the path the aligner takes, including the skip over the
  invented words
- one dot per transcript from eval/pauses (real readers with gaps)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from earwitness.align import FRAME_S, viterbi, word_letters  # noqa: E402
from earwitness.audio import load, peaks  # noqa: E402
from earwitness.check import acoustic, check  # noqa: E402
from earwitness.text import tokenize  # noqa: E402
from pauses import invented_words, strict_label  # noqa: E402

SAMPLE = ROOT / "samples" / "stroke_patient.wav"
# Whisper base's transcript of the sample, fixed so the video doesn't depend on a rerun
TRANSCRIPT = (ROOT / "video" / "assets" / "stroke_whisper.txt")


def stroke():
    x = load(str(SAMPLE))
    if not TRANSCRIPT.exists():
        r = check(x, None, "base.en")
        TRANSCRIPT.write_text(r["transcript"])
    text = TRANSCRIPT.read_text().strip()
    r = check(x, text)
    lo, hi = peaks(x, n=1600)
    words = [{"w": w["word"], "v": w["verdict"], "a": w["start"], "b": w["end"]} for w in r["words"]]
    return x, text, {
        "duration": r["duration"], "lo": lo, "hi": hi,
        "vad": r["vad"], "vadStep": r["vad_step"], "words": words,
        "claims": [{"text": c["text"], "a": c["start"], "b": c["end"]} for c in r["claims"]],
    }


def lattice(x, text, first_word, seconds_after):
    """Letter probabilities and the aligner's path from `first_word` to the end."""
    ac = acoustic()
    lp = ac.log_probs(x)
    toks = tokenize(text)
    letters = word_letters(toks, ac.vocab)
    path, kind, label, owner = viterbi(lp, letters, ac.blank, ac.vocab["|"])
    inv = {v: k for k, v in ac.vocab.items()}

    # rows: the letters of the words from first_word on, in order
    rows = [s for s in np.flatnonzero(kind == 1) if owner[s] >= first_word]
    row_of = {int(s): i for i, s in enumerate(rows)}
    placed = [t for t, s in enumerate(path) if int(s) in row_of]
    t0 = max(0, placed[0] - 15)
    t1 = min(len(lp), placed[-1] + int(seconds_after / FRAME_S))
    probs = np.exp(lp[t0:t1][:, label[rows]]).T  # rows x frames
    route = [row_of.get(int(path[t]), -1) for t in range(t0, t1)]
    return {
        "t0": t0 * FRAME_S, "frame": FRAME_S,
        "rows": [{"ch": inv[int(label[s])], "word": int(owner[s])} for s in rows],
        "words": {int(w): toks[w] for w in sorted({int(owner[s]) for s in rows})},
        "p": np.round(probs, 2).tolist(),
        "path": route,
    }


def dots():
    rows = [json.loads(l) for l in (ROOT / "eval" / "pauses" / "runs.jsonl").read_text().splitlines()]
    out = []
    for r in rows:
        if r["version"] != "gaps":
            continue
        tags = strict_label(r["whisper"], r["truth"])
        hal = invented_words(tags) >= 3
        inv = [f for t, f in zip(tags, r["flags"]) if t == "inserted" or t.startswith("dup:")]
        out.append([int(hal), int(hal and any(inv))])
    return out


def main():
    (ROOT / "video" / "assets").mkdir(exist_ok=True)
    x, text, s = stroke()
    # start the lattice at "then", two words before the invented "I don't know."
    toks = tokenize(text)
    first = max(i for i, w in enumerate(toks) if w.lower().startswith("then"))
    lat = lattice(x, text, first, seconds_after=3.0)
    data = {"stroke": s, "lattice": lat, "dots": dots()}
    (ROOT / "video" / "assets" / "data.js").write_text("export default " + json.dumps(data) + "\n")
    print("transcript:", text)
    print("lattice rows:", "".join(r["ch"] for r in lat["rows"]), "frames:", len(lat["path"]))
    print("dots:", len(data["dots"]), "hallucinating:", sum(d[0] for d in data["dots"]), "caught:", sum(d[1] for d in data["dots"]))


if __name__ == "__main__":
    main()
