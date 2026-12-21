"""Second opinion for sentences Whisper wrote more than once.

On real conversations Whisper's commonest invention is writing a sentence it
heard again: "Are you currently sexually active? Are you currently sexually
active?" when the doctor asked once. The listener can't tell that apart from a
person who really did repeat themselves, because the words are all there in the
audio once. So for every whole sentence written two or more times in a row, a
second recognizer (NVIDIA's Parakeet, run locally through sherpa-onnx) listens
to that stretch again, and copies it doesn't hear are struck.

Only whole sentences are checked. Parakeet tidies up false starts ("I haven't
got, I haven't got my glasses" comes out once), so a repeated fragment proves
nothing; a repeated full sentence does.

Optional: it runs only when the Parakeet model is on disk (see MODEL_DIR). The
hosted demo doesn't have it.
"""
import difflib
import os
import re
from pathlib import Path

from .audio import SR

MODEL_DIR = Path(os.environ.get(
    "EARWITNESS_PARAKEET",
    Path.home() / ".cache" / "earwitness-asr" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"))
MATCH = 0.6
_rec = None


def available():
    return (MODEL_DIR / "tokens.txt").exists()


def recognizer():
    global _rec
    if _rec is None:
        import sherpa_onnx as so
        f = lambda pat: str(sorted(MODEL_DIR.glob(pat))[0])  # noqa: E731
        _rec = so.OfflineRecognizer.from_transducer(
            f("encoder*.onnx"), f("decoder*.onnx"), f("joiner*.onnx"), str(MODEL_DIR / "tokens.txt"),
            num_threads=2, model_type="nemo_transducer")
    return _rec


def bare(word):
    return re.sub(r"[^a-z0-9']", "", word.lower())


def sentence_repeats(words):
    """(word positions, sentence length, copies) for each whole sentence written
    two or more times in a row. Sentences of one word ("No. No.") are left out."""
    idx = [i for i, w in enumerate(words) if w["verdict"] != "unscored"]
    t = [bare(words[i]["word"]) for i in idx]
    end = [words[i]["word"].rstrip().endswith((".", "?", "!")) for i in idx]
    n, out, used = len(t), [], set()
    for i in range(n):
        if i in used:
            continue
        for L in range(16, 1, -1):
            if i + 2 * L > n or not end[i + L - 1] or not all(t[i:i + L]):
                continue
            k = 1
            while i + (k + 1) * L <= n and t[i + k * L:i + (k + 1) * L] == t[i:i + L]:
                k += 1
            if k > 1:
                out.append(([idx[j] for j in range(i, i + k * L)], L, k))
                used.update(range(i, i + k * L))
                break
    return out


def times_heard(sentence, text):
    """How many times the sentence turns up in another recognizer's text."""
    P = [w for w in map(bare, sentence.split()) if w]
    G = [w for w in map(bare, text.split()) if w]
    n, c, i = len(P), 0, 0
    # a word dropped or added is fine for longer sentences, not for two-word ones
    sizes = {n - 1, n, n + 1} if n >= 3 else {n}
    while i + min(sizes) <= len(G):
        best = max(difflib.SequenceMatcher(None, P, G[i:i + L]).ratio() for L in sizes)
        if best >= MATCH:
            c += 1
            i += n
        else:
            i += 1
    return c


def listen(x, a, b, rec=None):
    rec = rec or recognizer()
    pad = 2.0 if b - a > 1 else 3.0
    s = rec.create_stream()
    s.accept_waveform(SR, x[max(0, int((a - pad) * SR)):int((b + pad) * SR)])
    rec.decode_stream(s)
    return s.result.text


def crosscheck(words, x, rec=None, heard_text=None):
    """Strike the copies of repeated sentences the second recognizer doesn't
    hear. Returns the positions struck. heard_text(a, b) can stand in for
    listening (the evals cache it)."""
    struck = []
    for span, L, k in sentence_repeats(words):
        times = [(words[j]["start"], words[j]["end"]) for j in span if words[j]["start"] is not None]
        if not times:
            continue
        a, b = min(t[0] for t in times), max(t[1] for t in times)
        text = heard_text(a, b) if heard_text else listen(x, a, b, rec)
        sentence = " ".join(words[j]["word"] for j in span[:L])
        extra = k - max(times_heard(sentence, text), 1)
        for j in span[len(span) - extra * L:] if extra > 0 else []:
            words[j]["verdict"] = "unheard"
            struck.append(j)
    return struck
