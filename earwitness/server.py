import io
import json
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .check import check, acoustic, vad

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
WEB = ROOT / "web"
MODELS = ["tiny.en", "base.en", "small.en"]

app = FastAPI()
lock = threading.Lock()


@app.on_event("startup")
def warm():
    acoustic()
    vad()


@app.get("/api/samples")
def samples():
    meta = json.loads((SAMPLES / "samples.json").read_text())
    return [m for m in meta if (SAMPLES / m["file"]).exists()]


@app.get("/samples/{name}")
def sample_file(name: str):
    p = (SAMPLES / name).resolve()
    if p.parent != SAMPLES or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.post("/api/check")
def run_check(
    audio: UploadFile | None = File(None),
    sample: str = Form(""),
    transcript: str = Form(""),
    model: str = Form("base.en"),
):
    if model not in MODELS:
        raise HTTPException(400, f"model must be one of {MODELS}")
    if audio is not None:
        src = io.BytesIO(audio.file.read())
        name = audio.filename or "upload"
    elif sample:
        p = (SAMPLES / sample).resolve()
        if p.parent != SAMPLES or not p.exists():
            raise HTTPException(404, "no such sample")
        src = str(p)
        name = sample
    else:
        raise HTTPException(400, "send an audio file or pick a sample")

    with lock:
        try:
            r = check(src, transcript.strip() or None, model)
        except ValueError as e:
            raise HTTPException(422, str(e))
    r["name"] = name
    return r


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
