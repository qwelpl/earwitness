import pytest

from earwitness.text import number_words, spoken, tokenize


def test_tokenize_keeps_punctuation_and_drops_whitespace():
    assert tokenize("  Hello,  world.\n\tHow are you? ") == ["Hello,", "world.", "How", "are", "you?"]
    assert tokenize("") == []
    assert tokenize(" \n ") == []


def test_tokenize_keeps_hyphenated_words_whole():
    # the UI shows one display word per token, spoken() splits it later
    assert tokenize("your son's eye-guprofen is ready") == ["your", "son's", "eye-guprofen", "is", "ready"]


@pytest.mark.parametrize("word,expected", [
    ("ECGs", ["E", "SEE", "GEES"]),
    ("IV.", ["I", "VE"]),
    ("I", ["I"]),
    ("A", ["A"]),
    ('"Hello,"', ["HELLO"]),
    ("Dr.", ["DR"]),
    ("1st", ["ONE"]),
    ("4:00", ["FOUR"]),
    ("eye-guprofen", ["EYE", "GUPROFEN"]),
    ("", []),
])
def test_spoken_forms(word, expected):
    assert spoken(word) == expected


def test_spoken_is_uppercase_letters_only():
    for word in ["Riverside", "Pharmacy,", "milliliters.", "son's", "6"]:
        for tok in spoken(word):
            assert tok == tok.upper()
            assert set(tok) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")


@pytest.mark.parametrize("n,expected", [
    (7, "seven"),
    (19, "nineteen"),
    (60, "sixty"),
    (100, "one hundred"),
    (1100, "eleven hundred"),
    (2000, "two thousand"),
    (2010, "twenty ten"),
    (12345, "twelve thousand three hundred forty five"),
    (1000000, "one zero zero zero zero zero zero"),
])
def test_number_words(n, expected):
    assert number_words(n) == expected
