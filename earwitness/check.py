import time

import numpy as np

from .align import score_words, FRAME_S
from .audio import load, peaks, SR
from .models import Acoustic, Vad
from .text import tokenize

UNHEARD = 0.25
DOUBTFUL = 0.55
QUIET = 0.15

_acoustic = None
_vad = None
_whisper = {}


def acoustic():
    global _acoustic
    if _acoustic is None:
        _acoustic = Acoustic()
    return _acoustic


def vad():
    global _vad
    if _vad is None:
        _vad = Vad()
    return _vad


def whisper_transcribe(x, model="base.en"):
    from faster_whisper import WhisperModel
    if model not in _whisper:
        _whisper[model] = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = _whisper[model].transcribe(x, vad_filter=False)
    return " ".join(s.text.strip() for s in segs)


def verdict(support, speech):
    if support is None:
        return "unscored"
    if support < UNHEARD or (speech < QUIET and support < DOUBTFUL):
        return "unheard"
    if support < DOUBTFUL:
        return "doubtful"
    return "heard"


def claims(words):
    """Group consecutive flagged words into the phrases a reviewer should look at."""
    out, cur = [], None
    for i, w in enumerate(words):
        bad = w["verdict"] in ("unheard", "doubtful")
        if bad:
            if cur is None:
                cur = {"first": i, "last": i}
            else:
                cur["last"] = i
        elif cur is not None and w["verdict"] != "unscored":
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    for c in out:
        ws = [w for w in words[c["first"]:c["last"] + 1] if w["start"] is not None]
        c["text"] = " ".join(w["word"] for w in words[c["first"]:c["last"] + 1])
        c["start"] = ws[0]["start"] if ws else None
        c["end"] = ws[-1]["end"] if ws else None
        c["speech"] = float(np.mean([w["speech"] for w in ws])) if ws else 0.0
        c["unheard"] = any(w["verdict"] == "unheard" for w in ws)
    return out


def check(audio, transcript=None, model="base.en"):
    t = time.time()
    x = load(audio) if not isinstance(audio, np.ndarray) else audio
    timings = {}

    if not transcript:
        transcript = whisper_transcribe(x, model)
        source = f"whisper {model}"
    else:
        source = "pasted"
    timings["transcribe"] = round(time.time() - t, 2)

    t = time.time()
    ac = acoustic()
    lp = ac.log_probs(x)
    timings["acoustic"] = round(time.time() - t, 2)

    t = time.time()
    vp = vad().probs(x)
    timings["vad"] = round(time.time() - t, 2)

    t = time.time()
    words = score_words(tokenize(transcript), lp, ac.vocab, ac.blank)
    timings["align"] = round(time.time() - t, 2)

    for w in words:
        if w["start"] is None:
            w["speech"] = None
            w["heard"] = ""
        else:
            w["speech"] = Vad.at(vp, w["start"], w["end"])
            a = max(0, int(w["start"] / FRAME_S) - 3)
            b = int(w["end"] / FRAME_S) + 3
            w["heard"] = ac.greedy(lp[a:b])
        w["verdict"] = verdict(w["support"], w["speech"] if w["speech"] is not None else 1.0)
        w["letters"] = [round(v, 3) for v in w["letters"]]
        for k in ("support", "speech", "start", "end"):
            if w[k] is not None:
                w[k] = round(w[k], 3)

    lo, hi = peaks(x)
    return {
        "source": source,
        "transcript": transcript,
        "duration": round(len(x) / SR, 3),
        "words": words,
        "claims": claims(words),
        "heard_all": ac.greedy(lp),
        "vad": np.round(vp, 2).tolist(),
        "vad_step": Vad.WIN / SR,
        "peaks": {"lo": lo, "hi": hi},
        "timings": timings,
    }
