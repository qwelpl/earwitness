import numpy as np
from collections import Counter

from .text import spoken

NEG = -1e30
FRAME_S = 0.02

# Gap states between words can soak up any frame at this cost (nats/frame), so
# speech that's missing from the transcript doesn't drag real words around.
WILDCARD = 3.0
# Cost per letter of declaring a word absent from the audio instead of placing
# it. A word the audio really contains costs ~0 to place, a hallucinated word costs
# far more than this to force onto silence or someone else's speech.
SKIP = 2.5
SKIP_BASE = 3.0
# long recordings are cut where at least RUN words in a row (LETTERS letters) are plainly heard;
# shorter runs let common phrases ("I don't know") match in the wrong place
RUN = 5
# Whisper segment starts used to cut long unanchored stretches (see score_anchored)
HINT_EARLY = 3.0
HINT_LATE = 1.0
PAUSE = 15  # frames of near-certain silence a cut sits in
HINT_GAP = 30.0
# how far a listener anchor may sit from Whisper's time for that segment
HINT_TRUST = 30.0
LETTERS = 16


def word_letters(words, vocab):
    # some recognisers write everything in capitals; don't read "THE" as T-H-E then
    text = "".join(words)
    shouting = any(c.isupper() for c in text) and not any(c.islower() for c in text)
    out = []
    for w in words:
        ids = [vocab[c] for part in spoken(w.lower() if shouting else w) for c in part if c in vocab and c != "|"]
        out.append(ids)
    return out


def build_graph(letters, blank):
    """State layout: G0 [w1 letters with blanks between] G1 [w2 ...] G2 ...

    Only words with letters get states; unpronounceable ones are left out.
    """
    kind, label, owner, skip_src, skip_cost = [], [], [], [], []

    def add(k, lab, w, src=-1, cost=0.0):
        kind.append(k)
        label.append(lab)
        owner.append(w)
        skip_src.append(src)
        skip_cost.append(cost)
        return len(kind) - 1

    prev_gap = add(0, blank, -1)
    for w, ids in enumerate(letters):
        if not ids:
            continue
        for j, c in enumerate(ids):
            if j:
                add(2, blank, w)
            add(1, c, w)
        prev_gap = add(0, blank, -1, prev_gap, SKIP_BASE + SKIP * len(ids))
    return (np.array(kind), np.array(label), np.array(owner),
            np.array(skip_src), np.array(skip_cost))


def viterbi(lp, letters, blank, sep, open_end=False):
    kind, label, owner, skip_src, skip_cost = build_graph(letters, blank)
    T, S = len(lp), len(kind)

    emit = lp[:, label].copy()
    gap_emit = np.maximum(np.maximum(lp[:, blank], lp[:, sep]), lp.max(-1) - WILDCARD)
    emit[:, kind == 0] = gap_emit[:, None]

    # a letter may follow the previous letter directly unless they're identical
    # (CTC needs a blank between repeats)
    jump_ok = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if kind[s] == 1 and kind[s - 2] == 1 and label[s] != label[s - 2]:
            jump_ok[s] = True
    has_skip = skip_src >= 0
    src = np.where(has_skip, skip_src, 0)

    alpha = np.full(S, NEG)
    alpha[0] = emit[0, 0]
    if S > 1:
        alpha[1] = emit[0, 1]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        cand = np.full((4, S), NEG)
        cand[0] = alpha
        cand[1, 1:] = alpha[:-1]
        cand[2, 2:] = alpha[:-2]
        cand[2, ~jump_ok] = NEG
        cand[3, has_skip] = alpha[src[has_skip]] - skip_cost[has_skip]
        choice = cand.argmax(0)
        alpha = cand[choice, np.arange(S)] + emit[t]
        back[t] = choice

    if open_end:
        # the audio may stop partway through the words; the rest are left unplaced
        end = int(np.flatnonzero(kind == 0)[alpha[kind == 0].argmax()])
    else:
        end = S - 1 if S < 2 or alpha[S - 1] >= alpha[S - 2] else S - 2
    path = np.empty(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        c = back[t, s]
        if c == 3:
            s = int(skip_src[s])
        else:
            s -= int(c)
    return path, kind, label, owner


def score_words(words, lp, vocab, blank, open_end=False):
    """Align the transcript and score how much of each word the audio supports.

    support is the mean over a word's letters of p(letter) / p(best symbol) at the
    letter's best frame. Heard letters sit near 1, letters forced onto silence or
    noise near 0. Words the aligner chose to skip get support 0.
    """
    letters = word_letters(words, vocab)
    inv = {v: k for k, v in vocab.items()}
    out = [{"word": w, "spelled": "".join(inv[c] for c in letters[i]), "start": None, "end": None,
            "support": None, "letters": [], "skipped": False} for i, w in enumerate(words)]
    if not any(letters):
        return out
    path, kind, label, owner = viterbi(lp, letters, blank, vocab["|"], open_end)
    best = lp.max(-1)

    frames = {}
    for t, s in enumerate(path):
        if kind[s] == 1:
            frames.setdefault(int(s), []).append(t)

    for s in np.flatnonzero(kind == 1):
        w = out[owner[s]]
        fr = frames.get(int(s))
        if not fr:
            continue
        rel = lp[fr, label[s]] - best[fr]
        w["letters"].append(float(np.exp(rel.max())))
        t0, t1 = fr[0] * FRAME_S, (fr[-1] + 1) * FRAME_S
        w["start"] = t0 if w["start"] is None else min(w["start"], t0)
        w["end"] = t1 if w["end"] is None else max(w["end"], t1)

    T = len(lp) * FRAME_S
    for i, w in enumerate(out):
        if not letters[i]:
            continue
        if not w["letters"]:
            w["skipped"] = True
            w["support"] = 0.0
            w["letters"] = [0.0] * len(letters[i])
        else:
            w["support"] = float(np.mean(w["letters"]))

    place_skipped(out, T)
    return out


def place_skipped(out, T):
    """Skipped words live in the stretch between their aligned neighbours."""
    for i, w in enumerate(out):
        if w["skipped"]:
            before = [o["end"] for o in out[:i] if o["end"] is not None and not o["skipped"]]
            after = [o["start"] for o in out[i + 1:] if o["start"] is not None and not o["skipped"]]
            w["start"] = before[-1] if before else 0.0
            w["end"] = after[0] if after else T


def heard_words(lp, vocab, blank):
    """The listener's own best guess, word by word: (spelling, first frame, last frame)."""
    inv = {v: k for k, v in vocab.items()}
    sep = vocab.get("|")
    ids = lp.argmax(-1)
    out, cur, start, prev = [], [], None, -1
    for t, i in enumerate(ids):
        i = int(i)
        if i != prev and i != blank:
            if i == sep:
                if cur:
                    out.append(("".join(cur), start, t))
                cur, start = [], None
            else:
                if not cur:
                    start = t
                cur.append(inv[i])
        prev = i
    if cur:
        out.append(("".join(cur), start, len(ids)))
    return out


def anchors(words, lp, vocab, blank, run=None):
    """Transcript words the listener plainly heard, in order: (word index, first frame).

    Matches the transcript against the listener's greedy reading and keeps runs of
    at least `run` identical words. A stretch of transcript that matches nothing
    (Whisper writing something else entirely) gets no anchors, so the long
    alignment can't be dragged off course by it."""
    import difflib
    run = run or RUN
    inv = {v: k for k, v in vocab.items()}
    said = ["".join(inv[c] for c in ls) for ls in word_letters(words, vocab)]
    heard = heard_words(lp, vocab, blank)
    got = [h[0] for h in heard]
    m = difflib.SequenceMatcher(None, said, got, autojunk=False)
    # words that start a stretch said more than once ("any ideas as to what...
    # any ideas as to what...") can be matched to the wrong copy, so they
    # don't anchor anything
    def grams(ws):
        return Counter(tuple(ws[i:i + run]) for i in range(len(ws) - run + 1))
    once_said, once_heard = grams(said), grams(got)
    out = []
    for a, b, n in m.get_matching_blocks():
        if n >= run and sum(len(said[a + k]) for k in range(n)) >= LETTERS:
            for k in range(n - run + 1):
                g = tuple(said[a + k:a + k + run])
                if once_said[g] == 1 and once_heard[g] == 1:
                    out.append((a + k, heard[b + k][1]))
    return out


def score_anchored(words, lp, vocab, blank, window=60.0, most=150.0, hints=None):
    """score_words for long audio, cut into pieces at words the listener plainly
    heard (see anchors()). Each piece is aligned closed, so a stretch of
    transcript with no sound behind it is skipped there instead of being smeared
    over the next minute of real speech. Pieces with no anchor for longer than
    `most` seconds fall back to score_long.

    hints are (word index, seconds) where Whisper said a segment starts. In busy
    talk with several people the listener rarely hears five words in a row
    cleanly, so anchors can be minutes apart and score_long drifts (on one dinner
    recording it put a sentence 40 s late and struck the minute around it). Long
    gaps between anchors are cut at Whisper's segment starts instead, a little
    early so a segment that starts late still fits."""
    T = len(lp)
    found = anchors(words, lp, vocab, blank)
    if hints:
        # a run heard in the wrong place (the same five words said again twenty
        # minutes later) would squeeze everything before it into too little audio;
        # drop anchors far from where Whisper put that part of the transcript
        import bisect
        idx = [k for k, _ in hints]
        def near(i, f):
            k = bisect.bisect_right(idx, i) - 1
            return k < 0 or abs(f * FRAME_S - hints[k][1]) <= HINT_TRUST
        found = [(i, f) for i, f in found if near(i, f)]
    cuts = [(0, 0)]  # (word index, frame) where each piece starts
    for i, f in found:
        if f - cuts[-1][1] >= window / FRAME_S and i > cuts[-1][0]:
            cuts.append((i, max(cuts[-1][1] + 1, f - 5)))
    cuts.append((len(words), T))
    if hints:
        # cut only in a pause near the segment start, so no word is split between pieces
        quiet = np.convolve(np.exp(lp[:, blank]), np.ones(PAUSE) / PAUSE, mode="same")
        filled = [cuts[0]]
        for (i, f), (j, g) in zip(cuts, cuts[1:]):
            if (g - f) * FRAME_S > most:
                for k, sec in hints:
                    lo, hi = max(0, int((sec - HINT_EARLY) / FRAME_S)), min(T, int((sec + HINT_LATE) / FRAME_S))
                    if hi <= lo:
                        continue
                    h = lo + int(np.argmax(quiet[lo:hi]))
                    if quiet[h] < 0.95:
                        continue
                    last_i, last_f = filled[-1]
                    if last_i < k < j and h - last_f >= HINT_GAP / FRAME_S and g - h >= HINT_GAP / FRAME_S:
                        filled.append((k, h))
            filled.append((j, g))
        cuts = filled
    out = []
    for (i, f), (j, g) in zip(cuts, cuts[1:]):
        if i == j:
            continue
        piece = words[i:j]
        if (g - f) * FRAME_S > most:
            part = score_long(piece, lp[f:g], vocab, blank)
        else:
            part = score_words(piece, lp[f:g], vocab, blank)
        off = f * FRAME_S
        for w in part:
            if w["start"] is not None:
                w["start"] += off
                w["end"] += off
        out += part
    return out


def score_long(words, lp, vocab, blank, window=60.0, ahead=20.0):
    """score_words for audio too long to align in one pass.

    Aligns window + ahead seconds at a time against the words not yet placed,
    keeps the words that landed inside the first `window` seconds (plus any
    skipped words between them), and starts the next window where the last kept
    word ends. Words near the far edge always get aligned again with more audio
    after them, so a cut never lands mid-word. The last window takes every word
    that's left.
    """
    win, more = int(window / FRAME_S), int(ahead / FRAME_S)
    rate = 4.5 * FRAME_S  # generous words per frame, so a window never runs short
    out, i, t0, T = [], 0, 0, len(lp)
    while i < len(words):
        last = t0 + win + more >= T
        t1 = T if last else t0 + win + more
        todo = words[i:] if last else words[i:i + int(rate * (t1 - t0)) + 20]
        part = score_words(todo, lp[t0:t1], vocab, blank, open_end=not last)
        off = t0 * FRAME_S
        for w in part:
            if w["start"] is not None:
                w["start"] += off
                w["end"] += off
        if last:
            out += part
            break
        cut = off + window
        keep = 0
        for k, w in enumerate(part):
            if w["start"] is not None and not w["skipped"] and w["end"] <= cut:
                keep = k + 1
        if keep:
            out += part[:keep]
            i += keep
            t0 = int(round(part[keep - 1]["end"] / FRAME_S))
        else:
            t0 += win
    place_skipped(out, T * FRAME_S)
    return out
