"""End to end on a bundled sample, with the real ONNX models.

Skipped when onnxruntime or the models aren't there (run `make setup` first).
Whisper isn't run: the transcript is the one Whisper tiny.en wrote for this
clip, saved alongside the demo video.
"""
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")

from earwitness.models import MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NEEDED = ["wav2vec2_q4.onnx", "vocab.json", "silero_vad.onnx"]

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not all((MODELS / f).exists() for f in NEEDED),
                       reason="models missing, run python get_models.py"),
]


@pytest.fixture(scope="module")
def result():
    from earwitness.check import check
    transcript = (ROOT / "video/assets/main_whisper.txt").read_text()
    return check(str(ROOT / "samples/child_dose.wav"), transcript)


def test_invented_dose_is_struck(result):
    assert [c["text"] for c in result["claims"]] == ["5 milliliters in a day."]
    tail = result["words"][-5:]
    assert [w["word"] for w in tail] == ["5", "milliliters", "in", "a", "day."]
    assert all(w["verdict"] == "unheard" for w in tail)


def test_no_real_word_is_struck(result):
    real = result["words"][:-5]
    struck = [w["word"] for w in real if w["verdict"] == "unheard"]
    assert struck == []
    # the real dose, said once, stays
    assert [w["verdict"] for w in real[18:20]] == ["heard", "heard"]


def test_report_shape(result):
    assert result["source"] == "pasted"
    assert result["duration"] == pytest.approx(64.37, abs=0.01)
    words = [w for w in result["words"] if w["start"] is not None]
    assert all(0 <= w["start"] <= w["end"] <= result["duration"] for w in words)
    assert len(result["peaks"]["lo"]) == len(result["peaks"]["hi"])


@pytest.mark.parametrize("written,said", [("15", "5"), ("50", "5"), ("Have", "5")])
def test_wrong_dose_number_gets_the_spoken_one(written, said):
    from earwitness.check import check
    text = (f"Riverside Pharmacy, please hold. Thanks for waging, your son's eye-guprofen is ready. "
            f"How much do I give him? {written} milliliters, every 6 hours. No more than 4 doses in a day.")
    words = check(str(ROOT / "samples/child_dose.wav"), text, "tiny.en", second_opinion=False)["words"]
    hit = [w for w in words if w.get("suggest_kind") == "number"]
    assert [(w["word"], w["suggest"]) for w in hit] == [(written, said)]


def test_right_dose_numbers_are_left_alone():
    from earwitness.check import check
    text = ("Riverside Pharmacy, please hold. Thanks for waging, your son's eye-guprofen is ready. "
            "How much do I give him? 5 milliliters, every 6 hours. No more than 4 doses in a day.")
    words = check(str(ROOT / "samples/child_dose.wav"), text, "tiny.en", second_opinion=False)["words"]
    assert not [w for w in words if w.get("suggest_kind") == "number"]
