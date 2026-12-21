from earwitness.crosscheck import crosscheck, sentence_repeats, times_heard


def said(text, t):
    return {"word": text, "verdict": "heard", "start": t, "end": t + 0.3}


def transcript(text):
    return [said(w, i * 0.4) for i, w in enumerate(text.split())]


def test_finds_whole_sentences_written_twice():
    ws = transcript("Okay. Are you currently sexually active? Are you currently sexually active? Yes.")
    (span, L, k), = sentence_repeats(ws)
    assert (L, k) == (5, 2) and span[0] == 1


def test_ignores_restarts_and_one_word_sentences():
    ws = transcript("I haven't got, I haven't got my glasses. No. No.")
    assert sentence_repeats(ws) == []


def test_counts_a_sentence_in_another_recognizers_text():
    assert times_heard("Thank you.", "Okay, thank you. Thank you. Bye.") == 2
    assert times_heard("Are you currently sexually active?", "if you don't mind me asking, are you currently sexually active") == 1


def test_strikes_copies_the_second_opinion_doesnt_hear():
    ws = transcript("Are you currently sexually active? Are you currently sexually active? Yes.")
    struck = crosscheck(ws, None, heard_text=lambda a, b: "are you currently sexually active yes")
    assert struck == [5, 6, 7, 8, 9]
    assert [w["verdict"] for w in ws[:5]] == ["heard"] * 5


def test_leaves_a_real_repeat_alone():
    ws = transcript("Six times a day. Six times a day.")
    assert crosscheck(ws, None, heard_text=lambda a, b: "six times a day six times a day") == []
