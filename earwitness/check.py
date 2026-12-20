import time

import numpy as np

from .align import score_long, score_words, FRAME_S
from .audio import load, peaks, SR
from .models import Acoustic, Vad
from .terms import suggest
from .text import tokenize

# The character model spells badly ("eight" comes out as "AY"), so weak letters
# alone don't mean much. What separates a hallucinated word from a misspelt real
# one is whether the aligner had to skip it, or park it on audio with no voice.
WEAK = 0.25
FAINT = 0.5
QUIET = 0.3
UNCLEAR = 0.35
# past this many seconds the aligner works through the audio a minute at a time
LONG = 120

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


def verdict(w):
    if w["support"] is None:
        return "unscored"
    if w["skipped"]:
        return "unclear" if w.get("spoken_over") else "unheard"
    if w["speech"] < QUIET and w["support"] < FAINT:
        return "unheard"
    if w["support"] < WEAK and w["speech"] < 0.5:
        return "unheard"
    if w["support"] < UNCLEAR:
        return "unclear"
    return "heard"


def claims(words):
    """Group consecutive unheard words into the phrases a reviewer should look at."""
    out, cur = [], None
    for i, w in enumerate(words):
        bad = w["verdict"] == "unheard"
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
        c["heard"] = ""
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
    align = score_long if len(x) > LONG * SR else score_words
    words = align(tokenize(transcript), lp, ac.vocab, ac.blank)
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

    # A skipped run is only a hallucination if the stretch it would occupy has no
    # speech the transcript leaves unexplained. If the acoustic model hears
    # letters there, or the voice detector fires long enough to have said it,
    # it's a mishearing or spelling mismatch ("8" vs "AY") instead.
    i = 0
    while i < len(words):
        if not words[i]["skipped"]:
            i += 1
            continue
        j = i
        while j < len(words) and (words[j]["skipped"] or words[j]["support"] is None):
            j += 1
        run = [w for w in words[i:j] if w["skipped"]]
        n = sum(len(w["letters"]) for w in run)
        s, e = run[0]["start"], run[0]["end"]
        dur = e - s
        # trim the edges, they're the neighbours' onsets and tails
        loose = len(ac.greedy(lp[int(s / FRAME_S) + 3:int(e / FRAME_S) - 3]).replace(" ", ""))
        if loose >= max(1, 0.3 * n) or (run[0]["speech"] >= 0.5 and dur >= 0.04 * n):
            for w in run:
                w["spoken_over"] = True
        i = j

    for w in words:
        w["verdict"] = verdict(w)
        w["letters"] = [round(v, 3) for v in w["letters"]]
        for k in ("support", "speech", "start", "end"):
            if w[k] is not None:
                w[k] = round(w[k], 3)

    suggest([w for w in words if w["verdict"] in ("heard", "unclear")], lp, ac.vocab, ac.blank)
    for w in words:
        if w.get("suggest"):
            w["verdict"] = "unclear"

    found = claims(words)
    for c in found:
        if c["start"] is not None:
            a = max(0, int(c["start"] / FRAME_S))
            b = int(c["end"] / FRAME_S)
            c["heard"] = ac.greedy(lp[a:b])

    lo, hi = peaks(x)
    return {
        "source": source,
        "transcript": transcript,
        "duration": round(len(x) / SR, 3),
        "words": words,
        "claims": found,
        "heard_all": ac.greedy(lp),
        "vad": np.round(vp, 2).tolist(),
        "vad_step": Vad.WIN / SR,
        "peaks": {"lo": lo, "hi": hi},
        "timings": timings,
    }
