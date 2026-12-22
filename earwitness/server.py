import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .audio import SR, load
from . import crosscheck
from .check import acoustic, check, second_opinion_on, vad, whisper_transcribe

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
WEB = ROOT / "web"
# The hosted demo leaves out small.en: it would not fit in the function's /tmp.
MODELS = os.environ.get("EARWITNESS_WHISPER", "tiny.en,base.en,small.en").split(",")


@asynccontextmanager
async def warm(app):
    # On Vercel the models are downloaded on first use instead, so startup stays short.
    if not os.environ.get("EARWITNESS_LAZY"):
        acoustic()
        vad()
    else:
        # the hosted demo starts cold: get the listener (and the second model, which
        # comes from GitHub) ready while the first visitor waits on Whisper
        start_prefetch()
    yield


_prefetching = False


def start_prefetch():
    global _prefetching
    if not _prefetching:
        _prefetching = True
        threading.Thread(target=prefetch, daemon=True).start()


def prefetch():
    try:
        acoustic()
        vad()
        if second_opinion_on():
            crosscheck.recognizer()
    except Exception as e:  # the request path loads them again and reports errors properly
        print("prefetch failed:", e, flush=True)


app = FastAPI(lifespan=warm)
lock = threading.Lock()


@app.get("/api/models")
def models():
    return MODELS


@app.get("/api/info")
def info():
    # the page asks for this as it opens, so a cold instance starts loading now
    if os.environ.get("EARWITNESS_LAZY"):
        start_prefetch()
    return {"second_opinion": second_opinion_on()}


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


def audio_source(audio, sample):
    if audio is not None:
        return io.BytesIO(audio.file.read()), audio.filename or "upload"
    if sample:
        p = (SAMPLES / sample).resolve()
        if p.parent != SAMPLES or not p.exists():
            raise HTTPException(404, "no such sample")
        return str(p), sample
    raise HTTPException(400, "send an audio file or pick a sample")


def check_model(model):
    if model not in MODELS:
        raise HTTPException(400, f"model must be one of {MODELS}")


@app.post("/api/transcribe")
def run_transcribe(
    audio: UploadFile | None = File(None),
    sample: str = Form(""),
    model: str = Form("base.en"),
):
    check_model(model)
    src, name = audio_source(audio, sample)
    with lock:
        try:
            x = load(src)
        except ValueError as e:
            raise HTTPException(422, str(e))
        t = time.time()
        text = whisper_transcribe(x, model)
    return {"name": name, "model": model, "transcript": text,
            "duration": round(len(x) / SR, 3), "seconds": round(time.time() - t, 2)}


@app.post("/api/check")
def run_check(
    audio: UploadFile | None = File(None),
    sample: str = Form(""),
    transcript: str = Form(""),
    model: str = Form("base.en"),
):
    check_model(model)
    src, name = audio_source(audio, sample)
    with lock:
        try:
            r = check(src, transcript.strip() or None, model)
        except ValueError as e:
            raise HTTPException(422, str(e))
    r["name"] = name
    return r


@app.get("/study")
@app.get("/study/")
def study():
    # the hosted demo doesn't serve folder indexes, so send people to the page itself
    return RedirectResponse("/study/index.html")


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
