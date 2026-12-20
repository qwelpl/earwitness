import numpy as np
import pytest

from earwitness.align import score_words, viterbi, word_letters
from earwitness.text import spoken, number_words

VOCAB = {"<pad>": 0, "|": 1, "A": 2, "B": 3, "C": 4, "D": 5, "E": 6, "O": 7, "G": 8, "T": 9}
BLANK = 0


def fake_lp(frames):
    """Log-probs where each frame is confidently one symbol (or blank)."""
    lp = np.full((len(frames), len(VOCAB)), -20.0)
    for t, sym in enumerate(frames):
        lp[t, VOCAB[sym]] = 0.0
    return lp


def audio_for(*words, pause=10):
    frames = ["<pad>"] * pause
    for w in words:
        for ch in w:
            frames += [ch, "<pad>"]
        frames += ["|"] + ["<pad>"] * pause
    return frames


def test_real_words_fully_supported():
    lp = fake_lp(audio_for("DOG", "CAT"))
    out = score_words(["dog", "cat"], lp, VOCAB, BLANK)
    assert [w["support"] for w in out] == [1.0, 1.0]
    assert not any(w["skipped"] for w in out)
    assert out[0]["end"] <= out[1]["start"]


def test_invented_word_is_skipped_not_displacing_neighbours():
    lp = fake_lp(audio_for("DOG", "CAT"))
    out = score_words(["dog", "bad", "egg", "cat"], lp, VOCAB, BLANK)
    by = {w["word"]: w for w in out}
    assert by["dog"]["support"] == 1.0
    assert by["cat"]["support"] == 1.0
    assert by["bad"]["support"] < 0.1
    assert by["egg"]["support"] < 0.1


def test_skipped_word_sits_between_neighbours():
    lp = fake_lp(audio_for("DOG", "CAT"))
    out = score_words(["dog", "toad", "cat"], lp, VOCAB, BLANK)
    toad = out[1]
    assert toad["skipped"]
    assert out[0]["end"] <= toad["start"] <= toad["end"] <= out[2]["start"]


@pytest.mark.parametrize("transcript", [
    ["toad", "dog", "cat"],
    ["dog", "toad", "cat"],
    ["dog", "cat", "toad"],
])
def test_invented_word_anywhere_leaves_real_words_in_place(transcript):
    lp = fake_lp(audio_for("DOG", "CAT"))
    clean = score_words(["dog", "cat"], lp, VOCAB, BLANK)
    out = {w["word"]: w for w in score_words(transcript, lp, VOCAB, BLANK)}
    assert out["toad"]["skipped"] and out["toad"]["support"] == 0.0
    for w in clean:
        assert (out[w["word"]]["start"], out[w["word"]]["end"]) == (w["start"], w["end"])
        assert not out[w["word"]]["skipped"]


def test_transcript_over_silence_is_all_skipped():
    lp = fake_lp(["<pad>"] * 40)
    out = score_words(["dog", "cat"], lp, VOCAB, BLANK)
    assert all(w["skipped"] and w["support"] == 0.0 for w in out)


def test_untranscribed_speech_does_not_shift_words():
    # audio says DOG BAD CAT, transcript leaves out BAD
    lp = fake_lp(audio_for("DOG", "BAD", "CAT"))
    out = score_words(["dog", "cat"], lp, VOCAB, BLANK)
    assert [w["support"] for w in out] == [1.0, 1.0]


def test_repeated_letters_need_a_blank():
    lp = fake_lp(audio_for("EGG"))
    out = score_words(["egg"], lp, VOCAB, BLANK)
    assert out[0]["support"] == 1.0


def test_unpronounceable_word_is_unscored():
    lp = fake_lp(audio_for("DOG"))
    out = score_words(["dog", "—"], lp, VOCAB, BLANK)
    assert out[1]["support"] is None


def test_viterbi_path_is_monotonic():
    lp = fake_lp(audio_for("DOG", "CAT"))
    letters = word_letters(["dog", "cat"], VOCAB)
    path, *_ = viterbi(lp, letters, BLANK, VOCAB["|"])
    assert np.all(np.diff(path) >= 0)


@pytest.mark.parametrize("word,expected", [
    ("ECG", ["E", "SEE", "GEE"]),
    ("8", ["EIGHT"]),
    ("2026", ["TWENTY", "TWENTY", "SIX"]),
    ("follow-up", ["FOLLOW", "UP"]),
    ("it's", ["IT'S"]),
    ("8:30", ["EIGHT", "THIRTY"]),
    ("—", []),
])
def test_spoken(word, expected):
    assert spoken(word) == expected


def test_number_words():
    assert number_words(0) == "zero"
    assert number_words(42) == "forty two"
    assert number_words(115) == "one hundred fifteen"
    assert number_words(1984) == "nineteen eighty four"


def test_all_caps_transcript_spelled_as_words():
    vocab = {c: i for i, c in enumerate("_|ABCDEFGHIJKLMNOPQRSTUVWXYZ'")}
    caps = word_letters(["THE", "CAT", "SAT"], vocab)
    lower = word_letters(["the", "cat", "sat"], vocab)
    assert caps == lower
    assert word_letters(["the", "NHS"], vocab)[1] != word_letters(["the", "nhs"], vocab)[1]
