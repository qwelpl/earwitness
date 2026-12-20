import pytest

pytest.importorskip("onnxruntime")

from earwitness.check import claims, verdict  # noqa: E402


def word(text="word", support=1.0, speech=1.0, skipped=False, start=0.0, end=0.5, **extra):
    return {"word": text, "support": support, "speech": speech, "skipped": skipped,
            "start": start, "end": end, **extra}


@pytest.mark.parametrize("w,expected", [
    (word(support=None, speech=None, start=None, end=None), "unscored"),
    (word(support=0.0, skipped=True, speech=0.0), "unheard"),
    # skipped, but there was speech nobody accounted for: probably a mishearing
    (word(support=0.0, skipped=True, speech=0.9, spoken_over=True), "unclear"),
    (word(support=0.4, speech=0.1), "unheard"),
    (word(support=0.2, speech=0.4), "unheard"),
    # weak letters on clear speech are only unclear, the char model spells badly
    (word(support=0.1, speech=0.9), "unclear"),
    (word(support=0.3, speech=0.9), "unclear"),
    (word(support=0.9, speech=0.9), "heard"),
    (word(support=0.9, speech=0.1), "heard"),
])
def test_verdict(w, expected):
    assert verdict(w) == expected


def report(*verdicts):
    out = []
    for i, v in enumerate(verdicts):
        w = word(f"w{i}", start=float(i), end=i + 0.5, speech=0.1 * i)
        if v == "unscored":
            w.update(support=None, start=None, end=None, speech=None)
        w["verdict"] = v
        out.append(w)
    return out


def test_claims_group_consecutive_unheard_words():
    found = claims(report("heard", "unheard", "unheard", "heard", "unheard"))
    assert [(c["first"], c["last"]) for c in found] == [(1, 2), (4, 4)]
    assert found[0]["text"] == "w1 w2"
    assert (found[0]["start"], found[0]["end"]) == (1.0, 2.5)
    assert found[0]["speech"] == pytest.approx(0.15)


def test_unscored_word_does_not_split_a_claim():
    # a dash or other unpronounceable token inside a hallucinated sentence
    found = claims(report("heard", "unheard", "unscored", "unheard", "heard"))
    assert len(found) == 1
    assert found[0]["text"] == "w1 w2 w3"


def test_unclear_word_ends_a_claim():
    found = claims(report("unheard", "unclear", "unheard"))
    assert [c["text"] for c in found] == ["w0", "w2"]


def test_no_claims_when_everything_is_heard():
    assert claims(report("heard", "unclear", "unscored", "heard")) == []
