import numpy as np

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


def viterbi(lp, letters, blank, sep):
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


def score_words(words, lp, vocab, blank):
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
    path, kind, label, owner = viterbi(lp, letters, blank, vocab["|"])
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

    # skipped words live in the stretch between their aligned neighbours
    for i, w in enumerate(out):
        if w["skipped"]:
            before = [o["end"] for o in out[:i] if o["end"] is not None and not o["skipped"]]
            after = [o["start"] for o in out[i + 1:] if o["start"] is not None and not o["skipped"]]
            w["start"] = before[-1] if before else 0.0
            w["end"] = after[0] if after else T
    return out
