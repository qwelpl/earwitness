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


def W(text, verdict):
    return [{"word": w, "verdict": verdict, "start": 0.0, "end": 1.0} for w in text.split()]


def test_rescue_unstrikes_words_heard_in_place():
    from earwitness.crosscheck import rescue
    ws = W("so how are", "heard") + W("you feeling", "unheard") + W("today then", "heard")
    assert rescue(ws, None, heard_text=lambda a, b: "so how are you feeling today then") == [3, 4]
    assert all(w["verdict"] != "unheard" for w in ws)


def test_rescue_leaves_inventions_and_copies():
    from earwitness.crosscheck import rescue
    dose = W("the dose is", "heard") + W("five hundred milligrams", "unheard") + W("twice daily", "heard")
    copy = W("okay bye. thank you.", "heard") + W("thank you.", "unheard")
    assert rescue(dose, None, heard_text=lambda a, b: "the dose is twice daily") == []
    assert rescue(copy, None, heard_text=lambda a, b: "okay bye thank you") == []


def test_rescue_keeps_what_the_repeat_check_struck():
    from earwitness.crosscheck import rescue
    ws = W("so how are", "heard") + W("you feeling", "unheard") + W("today then", "heard")
    assert rescue(ws, None, heard_text=lambda a, b: "so how are you feeling today then", keep={3}) == []
