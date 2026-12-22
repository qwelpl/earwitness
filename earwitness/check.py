import shutil
import hashlib
import os
import threading
import re
import time
from pathlib import Path

import numpy as np

from . import crosscheck
from .align import score_anchored, score_words, FRAME_S
from .audio import load, peaks, SR
from .models import Acoustic, Vad
from .terms import suggest, suggest_numbers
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
# the server may load these from a background thread while a request needs them
_loading = threading.Lock()


def acoustic():
    global _acoustic
    with _loading:
        if _acoustic is None:
            _acoustic = Acoustic()
    return _acoustic


def vad():
    global _vad
    with _loading:
        if _vad is None:
            _vad = Vad()
    return _vad


_whisper_lock = threading.Lock()


def whisper_model(model):
    # one load per model, even when the warm-up thread and a request ask at once
    with _whisper_lock:
        if model not in _whisper:
            from faster_whisper import WhisperModel
            _whisper[model] = WhisperModel(model, device="cpu", compute_type="int8")
            if os.environ.get("EARWITNESS_LAZY"):
                # the hosted demo's /tmp is nearly full of its own packages: once the
                # model is in memory its files go, so the next one has room to download
                shutil.rmtree(Path(os.environ.get("HF_HOME", "/tmp/hf")) / "hub" /
                              f"models--Systran--faster-whisper-{model}", ignore_errors=True)
    return _whisper[model]


def whisper_segments(x, model="base.en"):
    """[(start, end, text)] from faster-whisper, as the app runs it."""
    segs, _ = whisper_model(model).transcribe(x, vad_filter=False)
    return [(s.start, s.end, s.text.strip()) for s in segs]


def whisper_transcribe(x, model="base.en"):
    return " ".join(t for _, _, t in whisper_segments(x, model))


def segment_hints(segments):
    """(word index, start seconds) for each Whisper segment, in transcript order."""
    out, n = [], 0
    for a, _, text in segments:
        k = len(tokenize(text))
        if k:
            out.append((n, a))
        n += k
    return out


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


BACKCHANNEL = {"okay", "ok", "yeah", "yes", "yep", "no", "right", "alright", "sure", "hello", "hi", "bye", "thanks"}
FILLERS = {"uh", "um", "umm", "uhm", "er", "erm", "hmm", "mm", "mhm"}


def bare(word):
    return re.sub(r"[^a-z']", "", word.lower())


TIGHT = 1.5       # seconds between the heard words either side of a lone unheard word
TIGHT_WORD = 0.5  # more for each extra word


def voiced(w):
    """A neighbour that is plainly part of someone talking."""
    return w is not None and w["verdict"] != "unheard" and (w["speech"] or 0) >= 0.5


def settle(words):
    """Second pass over the verdicts, for natural conversation.

    In casual speech the listener misses short, swallowed words ("you", "of",
    "okay") all the time, so the aligner skips them even though someone is
    talking. A made-up passage looks different: three or more words, or a word
    stuck on repeat, or words sitting where nobody is speaking. So one or two
    unheard words with someone audibly talking on both sides are only kept when
    there's no voice under them.
    Fillers are never struck; a made-up "um" can't hurt anyone, and neither can a
    lone "okay".
    """
    for w in words:
        if w["verdict"] == "unheard" and bare(w["word"]) in FILLERS:
            w["verdict"] = "unclear"
    scored = [i for i, w in enumerate(words) if w["verdict"] != "unscored"]
    # A lone "okay" or "yeah" is usually the other person murmuring along, too
    # quietly for the listener. Struck on its own it's almost always wrong, and a
    # made-up one changes nothing. Runs and loops of them are still struck.
    for k, i in enumerate(scored):
        w = words[i]
        if w["verdict"] != "unheard" or bare(w["word"]) not in BACKCHANNEL:
            continue
        near = [words[scored[j]] for j in (k - 1, k + 1) if 0 <= j < len(scored)]
        if any(n["verdict"] == "unheard" for n in near):
            continue
        if sum(bare(n["word"]) == bare(w["word"]) for n in near) >= 2:
            continue
        w["verdict"] = "unclear"
    k = 0
    while k < len(scored):
        if words[scored[k]]["verdict"] != "unheard":
            k += 1
            continue
        m = k
        while m < len(scored) and words[scored[m]]["verdict"] == "unheard":
            m += 1
        run = [words[i] for i in scored[k:m]]
        sides = [words[scored[k - 1]] if k > 0 else None, words[scored[m]] if m < len(scored) else None]
        k = m
        if len(run) >= 3 or None in sides:
            continue
        speech = [w["speech"] for w in run if w["speech"] is not None]
        # one or two words squeezed between two heard words said moments apart:
        # nobody had time to say anything else there, so the listener just missed
        # them (quiet voices across a room do this a lot)
        tight = (sides[0].get("end") is not None and sides[1].get("start") is not None
                 and all(w["verdict"] != "unheard" for w in sides)
                 and sides[1]["start"] - sides[0]["end"] <= TIGHT + TIGHT_WORD * (len(run) - 1))
        if not tight and not all(voiced(w) for w in sides):
            continue
        if not tight and (not speech or sum(speech) / len(speech) < QUIET):
            continue
        # part of a loop ("Nothing. Nothing. Nothing.")? keep it
        i = scored.index(words.index(run[0]))
        same = bare(run[0]["word"])
        loop = 1
        for d in (-1, 1):
            j = i + d
            while 0 <= j < len(scored) and bare(words[scored[j]]["word"]) == same and same:
                loop += 1
                j += d
        if loop - 1 + len(run) >= 3 and all(bare(w["word"]) == same for w in run):
            continue
        for w in run:
            w["verdict"] = "unclear"


def repeats(words):
    """Whisper's other habit on real calls: writing a phrase again ("Nothing.
    Nothing. Nothing.", a whole question twice). People repeat themselves too, so
    a repeat on its own proves nothing; a later copy is struck only when most of
    its words weren't clearly heard (the audio only had room for one copy)."""
    idx = [i for i, w in enumerate(words) if w["verdict"] != "unscored"]
    t = [bare(words[i]["word"]) for i in idx]
    n, i = len(t), 0
    while i < n:
        best = None
        for L in range(1, 17):
            if i + 2 * L > n or not all(t[i:i + L]):
                break
            k = 1
            while i + (k + 1) * L <= n and t[i + k * L:i + (k + 1) * L] == t[i:i + L]:
                k += 1
            if k > 1 and (L >= 2 or k >= 3) and (best is None or (k - 1) * L > (best[1] - 1) * best[0]):
                best = (L, k)
        if not best:
            i += 1
            continue
        L, k = best
        later = [words[idx[j]] for j in range(i + L, i + k * L)]
        if sum(w["verdict"] != "heard" for w in later) >= 0.6 * len(later):
            for w in later:
                w["verdict"] = "unheard"
        i += k * L


def doubles(words):
    """One extra copy of a word or two ("Thank you. Thank you.", "I, I") is
    left alone: people do it all the time, and if Whisper made it up it changes
    nothing a reader would act on. Three copies or more are still struck."""
    idx = [i for i, w in enumerate(words) if w["verdict"] != "unscored"]
    t = [bare(words[i]["word"]) for i in idx]
    n = len(idx)
    for L in (2, 1):
        for i in range(n - 2 * L + 1):
            if not all(t[i:i + L]) or t[i:i + L] != t[i + L:i + 2 * L]:
                continue
            # a third copy nearby makes it a loop ("Nothing. Nothing. Yeah. Nothing.")
            near = range(max(0, i - 6), min(n - L + 1, i + 2 * L + 6))
            if sum(t[j:j + L] == t[i:i + L] for j in near) >= 3:
                continue
            pair = [words[idx[j]] for j in range(i, i + 2 * L)]
            # part of a longer struck passage ("bulk. A bit of bulk.")? leave it
            edge = [words[idx[j]] for j in (i - 1, i + 2 * L) if 0 <= j < n]
            if any(w["verdict"] == "unheard" for w in edge):
                continue
            if sum(w["verdict"] == "unheard" for w in pair) <= L:
                for w in pair:
                    if w["verdict"] == "unheard":
                        w["verdict"] = "unclear"


def resettle(text, verdicts, speech, starts=None, ends=None):
    """settle() applied to verdicts saved by an older version, for the evals."""
    n = len(verdicts)
    starts, ends = starts or [None] * n, ends or [None] * n
    words = [{"word": w, "verdict": v, "speech": sp, "start": a, "end": b}
             for w, v, sp, a, b in zip(tokenize(text), verdicts, speech, starts, ends)]
    settle(words)
    repeats(words)
    doubles(words)
    return [w["verdict"] for w in words]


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


def second_opinion_on():
    on = os.environ.get("EARWITNESS_SECOND_OPINION", "1" if (crosscheck.BUNDLED / "url.txt").exists() else "0")
    return on == "1" and crosscheck.available()


def saved_listening(path):
    """Where the listener's output for a bundled sample is kept. It depends only
    on the audio, so the hosted demo doesn't have to recompute it on a slow CPU."""
    p = Path(path)
    digest = hashlib.sha1(p.read_bytes()).hexdigest()[:12]
    return p.parent / "listener" / f"{p.stem}.{digest}.npy"


def listened(audio, x, ac):
    if isinstance(audio, (str, Path)) and Path(audio).parent.name == "samples":
        saved = saved_listening(audio)
        if saved.exists():
            return np.load(saved)
    return ac.log_probs(x)


def check(audio, transcript=None, model="base.en", second_opinion=None, segments=None):
    t = time.time()
    x = load(audio) if not isinstance(audio, np.ndarray) else audio
    timings = {}

    if not transcript:
        segments = whisper_segments(x, model)
        transcript = " ".join(t for _, _, t in segments)
        source = f"whisper {model}"
    else:
        source = "pasted"
    timings["transcribe"] = round(time.time() - t, 2)

    t = time.time()
    ac = acoustic()
    lp = listened(audio, x, ac)
    timings["acoustic"] = round(time.time() - t, 2)

    t = time.time()
    vp = vad().probs(x)
    timings["vad"] = round(time.time() - t, 2)

    t = time.time()
    if len(x) > LONG * SR:
        hints = segment_hints(segments) if segments else None
        if hints and hints and sum(len(tokenize(t)) for _, _, t in segments) != len(tokenize(transcript)):
            hints = None  # segments don't belong to this transcript
        words = score_anchored(tokenize(transcript), lp, ac.vocab, ac.blank, hints=hints)
    else:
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
    suggest_numbers(words, lp, ac.vocab, ac.blank)
    for w in words:
        if w.get("suggest"):
            w["verdict"] = "unclear"

    settle(words)
    repeats(words)
    doubles(words)
    if second_opinion is None:
        second_opinion = second_opinion_on()
    if second_opinion:
        t = time.time()
        struck = crosscheck.crosscheck(words, x)
        crosscheck.rescue(words, x, keep=set(struck))
        timings["second_opinion"] = round(time.time() - t, 2)
    found = claims(words)
    for c in found:
        if c["start"] is not None:
            a = max(0, int(c["start"] / FRAME_S))
            b = int(c["end"] / FRAME_S)
            c["heard"] = ac.greedy(lp[a:b])
            if second_opinion:
                # what the second model makes of the same stretch, shown next to the listener's
                # (bits of the neighbouring words at the edges come out as one or two letters)
                got = crosscheck.listen(x, c["start"], c["end"], pad=0.1).split()
                c["second"] = " ".join(w for w in got if len(w.strip(".,?!")) > 2 or len(got) > 2)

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
