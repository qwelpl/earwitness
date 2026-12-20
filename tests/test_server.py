import json
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from earwitness.server import app  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# not used as a context manager, so the startup hook doesn't load the models
client = TestClient(app)


def test_samples_list_matches_files():
    listed = client.get("/api/samples").json()
    meta = json.loads((ROOT / "samples/samples.json").read_text())
    assert [s["file"] for s in listed] == [m["file"] for m in meta if (ROOT / "samples" / m["file"]).exists()]
    assert "child_dose.wav" in [s["file"] for s in listed]


def test_sample_file_served():
    r = client.get("/samples/child_dose.wav")
    assert r.status_code == 200
    assert r.content[:4] == b"RIFF"


@pytest.mark.parametrize("name", ["..%2Fapp.py", "nope.wav"])
def test_sample_file_stays_in_samples(name):
    assert client.get(f"/samples/{name}").status_code == 404


def test_check_rejects_unknown_model():
    r = client.post("/api/check", data={"sample": "child_dose.wav", "model": "large-v3"})
    assert r.status_code == 400


def test_check_needs_audio():
    r = client.post("/api/check", data={"model": "base.en"})
    assert r.status_code == 400
