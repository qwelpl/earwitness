import random

from earwitness.align import FRAME_S, score_long, score_words
from test_align import BLANK, VOCAB, audio_for, fake_lp

WORDS = ["dog", "cat", "bad", "egg", "toad", "cod", "gab", "dab", "bag", "tag"]


def speech(n, seed=0):
    rng = random.Random(seed)
    return [rng.choice(WORDS) for _ in range(n)]


def windows(seconds):
    # a window of a few seconds at 20 ms frames, so a short fake clip needs several
    return {"window": seconds, "ahead": seconds / 2}


def spot(w):
    return round(w["start"], 3), round(w["end"], 3), w["support"], w["skipped"]


def test_matches_single_pass():
    said = speech(60)
    lp = fake_lp(audio_for(*[w.upper() for w in said], pause=8))
    whole = score_words(said, lp, VOCAB, BLANK)
    long = score_long(said, lp, VOCAB, BLANK, **windows(2.0))
    assert len(long) > 0 and len(lp) * FRAME_S > 10
    assert [spot(w) for w in long] == [spot(w) for w in whole]


def test_invented_words_skipped_across_windows():
    said = speech(60, seed=1)
    lp = fake_lp(audio_for(*[w.upper() for w in said], pause=8))
    text = said[:30] + ["goat", "date", "bead"] + said[30:] + ["gate", "dote"]
    out = score_long(text, lp, VOCAB, BLANK, **windows(2.0))
    assert [w["word"] for w in out] == text
    flagged = [i for i, w in enumerate(out) if w["skipped"]]
    assert flagged == [30, 31, 32, 63, 64]
    assert all(w["support"] == 1.0 for i, w in enumerate(out) if i not in flagged)
    assert out[29]["end"] <= out[30]["start"] <= out[32]["end"] <= out[33]["start"]


def test_silence_longer_than_a_window():
    said = speech(10, seed=2)
    frames = audio_for(*[w.upper() for w in said[:5]], pause=8) + ["<pad>"] * 400 + \
        audio_for(*[w.upper() for w in said[5:]], pause=8)
    lp = fake_lp(frames)
    text = said[:5] + ["goat", "goat", "date"] + said[5:]
    out = score_long(text, lp, VOCAB, BLANK, **windows(2.0))
    assert [w["skipped"] for w in out] == [False] * 5 + [True] * 3 + [False] * 5
    assert out[5]["start"] == out[4]["end"] and out[7]["end"] == out[8]["start"]


def test_anchored_matches_single_pass():
    from earwitness.align import score_anchored
    said = speech(60, seed=2)
    lp = fake_lp(audio_for(*[w.upper() for w in said], pause=8))
    whole = score_words(said, lp, VOCAB, BLANK)
    out = score_anchored(said, lp, VOCAB, BLANK, window=2.0)
    assert [w["skipped"] for w in out] == [w["skipped"] for w in whole]
    assert all(w["support"] == 1.0 for w in out)


def test_anchored_not_dragged_by_garbled_opening():
    # Whisper writes a long stretch nobody said before the real conversation; the
    # windowed aligner smears it over the real speech and falls behind for good
    from earwitness.align import score_anchored
    said = speech(80, seed=3)
    lp = fake_lp(audio_for(*[w.upper() for w in said], pause=8))
    junk = ["goat", "date", "bead", "gate", "dote", "toga", "deco"] * 4
    text = said[:2] + junk + said[2:]
    out = score_anchored(text, lp, VOCAB, BLANK, window=2.0)
    real = [w for i, w in enumerate(out) if not 2 <= i < 2 + len(junk)]
    assert sum(w["skipped"] for w in real) <= 2
    assert sum(w["skipped"] for w in out[2:2 + len(junk)]) >= len(junk) - 2


def test_anchored_handles_a_sentence_said_twice():
    from earwitness.align import score_anchored
    said = speech(40, seed=4)
    q = ["toad", "egg", "bad", "cod", "gab", "dab", "tag"]
    talk = said[:20] + q + said[20:30] + q + said[30:]
    lp = fake_lp(audio_for(*[w.upper() for w in talk], pause=8))
    out = score_anchored(talk, lp, VOCAB, BLANK, window=1.0)
    assert sum(w["skipped"] for w in out) == 0
