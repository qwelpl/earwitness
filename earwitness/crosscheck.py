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
import threading
from pathlib import Path

from .audio import SR

# The FRONTIER demo ships models/second/url.txt naming a small model (NeMo
# FastConformer CTC, sherpa-onnx's release) that is fetched into /tmp on first
# use, since it doesn't fit in the function bundle. Otherwise Parakeet from the cache.
BUNDLED = Path(__file__).resolve().parent.parent / "models" / "second"
FETCHED = Path("/tmp/earwitness-second")
MODEL_DIR = Path(os.environ.get(
    "EARWITNESS_PARAKEET",
    FETCHED if (BUNDLED / "url.txt").exists()
    else Path.home() / ".cache" / "earwitness-asr" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"))


def fetch():
    """Downloads and unpacks the model named in models/second/url.txt."""
    import tarfile
    import urllib.request
    url = (BUNDLED / "url.txt").read_text().strip()
    FETCHED.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r, tarfile.open(fileobj=r, mode="r|bz2") as t:
        for m in t:
            name = Path(m.name).name
            if m.isfile() and name in ("model.int8.onnx", "tokens.txt"):
                part = FETCHED / (name + ".part")
                part.write_bytes(t.extractfile(m).read())
                part.rename(FETCHED / name)
MATCH = 0.6
_rec = None
_rec_lock = threading.Lock()


def available():
    return (MODEL_DIR / "tokens.txt").exists() or (BUNDLED / "url.txt").exists()


def recognizer():
    with _rec_lock:
        return _recognizer()


def _recognizer():
    global _rec
    if _rec is None:
        import sherpa_onnx as so
        if not (MODEL_DIR / "model.int8.onnx").exists() and (BUNDLED / "url.txt").exists():
            fetch()
        f = lambda pat: str(sorted(MODEL_DIR.glob(pat))[0])  # noqa: E731
        if list(MODEL_DIR.glob("encoder*.onnx")):
            _rec = so.OfflineRecognizer.from_transducer(
                f("encoder*.onnx"), f("decoder*.onnx"), f("joiner*.onnx"), str(MODEL_DIR / "tokens.txt"),
                num_threads=2, model_type="nemo_transducer")
        else:
            # a single-file NeMo CTC model (FastConformer), small enough to host
            _rec = so.OfflineRecognizer.from_nemo_ctc(f("model*.onnx"), str(MODEL_DIR / "tokens.txt"), num_threads=2)
        if os.environ.get("EARWITNESS_LAZY") and (BUNDLED / "url.txt").exists():
            # downloaded to /tmp on the hosted demo, and in memory now: free the disk for Whisper
            for p in MODEL_DIR.glob("*.onnx"):
                p.unlink()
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


def listen(x, a, b, rec=None, pad=None):
    rec = rec or recognizer()
    if pad is None:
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


def struck_runs(words):
    """Runs of struck words, as lists of positions (unscored words don't split a run)."""
    idx = [i for i, w in enumerate(words) if w["verdict"] != "unscored"]
    runs, cur = [], []
    for i in idx:
        if words[i]["verdict"] == "unheard":
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs, idx


def rescue(words, x, rec=None, heard_text=None, keep=(), side=2):
    """Unstrike runs the second recognizer plainly hears, in place, between the
    same neighbours. The listener misses quiet or overlapped speech; Parakeet
    usually doesn't, and it has no reason to write a passage nobody said.
    A copy of the words next to it ("thank you. thank you.") isn't rescued: the
    neighbours have to line up too, so one heard "thank you" can't cover both.
    Returns the positions unstruck."""
    runs, idx = struck_runs(words)
    pos = {i: k for k, i in enumerate(idx)}
    saved = []
    for run in runs:
        if any(i in keep for i in run):
            continue
        k0, k1 = pos[run[0]], pos[run[-1]]
        before = [idx[k] for k in range(max(0, k0 - side), k0)]
        after = [idx[k] for k in range(k1 + 1, min(len(idx), k1 + 1 + side))]
        span = before + run + after
        times = [(words[j]["start"], words[j]["end"]) for j in span if words[j]["start"] is not None]
        if not times:
            continue
        a, b = min(t[0] for t in times), max(t[1] for t in times)
        text = heard_text(a, b) if heard_text else listen(x, a, b, rec)
        said = [bare(words[j]["word"]) for j in span]
        got = [w for w in map(bare, text.split()) if w]
        at = {}
        for p, q, n in difflib.SequenceMatcher(None, said, got, autojunk=False).get_matching_blocks():
            for d in range(n):
                at[p + d] = q + d
        r0, r1 = len(before), len(before) + len(run)
        inside = [k for k in range(r0, r1) if said[k]]
        hit = [k for k in inside if k in at]
        if not inside or len(hit) < 0.75 * len(inside):
            continue
        # some of the words on each side must be heard too, around it
        left = [at[k] for k in range(r0) if k in at]
        right = [at[k] for k in range(r1, len(said)) if k in at]
        if (before and not left) or (after and not right):
            continue
        lo = max(left, default=-1)
        hi = min(right, default=len(got))
        if not all(lo < at[k] < hi for k in hit):
            continue
        for j in run:
            words[j]["verdict"] = "unclear"
            saved.append(j)
    return saved
