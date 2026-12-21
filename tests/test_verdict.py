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


def said(text, verdict, speech):
    return {"word": text, "verdict": verdict, "speech": speech}


def test_settle_keeps_a_swallowed_word_in_running_speech():
    from earwitness.check import settle
    ws = [said("how", "heard", 1.0), said("you", "unheard", 0.9), said("doing", "heard", 1.0)]
    settle(ws)
    assert ws[1]["verdict"] == "unclear"


def test_settle_still_strikes_words_over_silence_and_long_runs():
    from earwitness.check import settle
    quiet = [said("fine", "heard", 1.0), said("five", "unheard", 0.05), said("ml", "heard", 1.0)]
    long = [said("ok", "heard", 1.0)] + [said(w, "unheard", 0.9) for w in "five ml a day".split()] + [said("ok", "heard", 1.0)]
    loop = [said("Nothing.", "heard", 1.0), said("Nothing.", "heard", 1.0), said("Nothing.", "unheard", 0.9),
            said("right", "heard", 1.0)]
    for ws in (quiet, long, loop):
        settle(ws)
    assert quiet[1]["verdict"] == "unheard"
    assert all(w["verdict"] == "unheard" for w in long[1:-1])
    assert loop[2]["verdict"] == "unheard"


def test_settle_never_strikes_fillers():
    from earwitness.check import settle
    ws = [said("um,", "unheard", 0.0)]
    settle(ws)
    assert ws[0]["verdict"] == "unclear"


def test_repeats_strikes_a_copy_the_audio_has_no_room_for():
    from earwitness.check import repeats
    real = [said(w, "heard", 1.0) for w in "do you have any discharge".split()]
    copy = [said(w, "unclear", 1.0) for w in "do you have any discharge".split()]
    ws = real + copy
    repeats(ws)
    assert all(w["verdict"] == "heard" for w in ws[:5])
    assert all(w["verdict"] == "unheard" for w in ws[5:])


def test_repeats_leaves_people_repeating_themselves():
    from earwitness.check import repeats
    ws = [said(w, "heard", 1.0) for w in "no no no it's not good it's not good".split()]
    repeats(ws)
    assert all(w["verdict"] == "heard" for w in ws)


def test_settle_keeps_a_lone_word_squeezed_between_close_words():
    from earwitness.check import settle
    ws = [{"word": "I", "verdict": "heard", "speech": 0.9, "start": 1.0, "end": 1.2},
          {"word": "you", "verdict": "unheard", "speech": 0.1, "start": 1.2, "end": 1.2},
          {"word": "think", "verdict": "heard", "speech": 0.9, "start": 1.5, "end": 1.8}]
    settle(ws)
    assert ws[1]["verdict"] == "unclear"


def test_settle_leaves_a_lone_okay_alone_but_strikes_loops():
    from earwitness.check import settle
    lone = [said("fine.", "heard", 1.0), said("Okay.", "unheard", 0.1), said("So", "heard", 1.0)]
    loop = [said("fine.", "heard", 1.0)] + [said("Okay.", "unheard", 0.0) for _ in range(3)] + [said("So", "heard", 1.0)]
    tail = [said("fine.", "heard", 1.0), said("Thank", "unheard", 0.0), said("you.", "unheard", 0.0),
            said("Bye.", "unheard", 0.0)]
    for ws in (lone, loop, tail):
        settle(ws)
    assert lone[1]["verdict"] == "unclear"
    assert all(w["verdict"] == "unheard" for w in loop[1:-1])
    assert all(w["verdict"] == "unheard" for w in tail[1:])


def test_doubles_leaves_one_extra_copy_but_not_loops():
    from earwitness.check import doubles
    pair = [said("fine.", "heard", 1.0), said("Thank", "heard", 1.0), said("you.", "heard", 1.0),
            said("Thank", "unheard", 0.9), said("you.", "unheard", 0.9)]
    loop = [said("Nothing.", "heard", 1.0)] + [said("Nothing.", "unheard", 0.9) for _ in range(2)]
    for ws in (pair, loop):
        doubles(ws)
    assert all(w["verdict"] != "unheard" for w in pair)
    assert [w["verdict"] for w in loop[1:]] == ["unheard", "unheard"]


def test_doubles_skips_a_loop_broken_by_another_word():
    from earwitness.check import doubles
    ws = [said("Nothing.", "heard", 1.0), said("Yeah.", "heard", 1.0), said("Nothing.", "heard", 1.0),
          said("Nothing.", "unheard", 0.9), said("right", "heard", 1.0)]
    doubles(ws)
    assert ws[3]["verdict"] == "unheard"
