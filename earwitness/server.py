import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .audio import SR, load
from . import crosscheck
from .check import acoustic, check, second_opinion_on, vad, whisper_model, whisper_segments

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


loaded = {}


def prefetch():
    t = time.time()
    try:
        # the one-click sample needs Whisper first, so it loads first
        for name, f in [("whisper", lambda: whisper_model(MODELS[0])), ("listener", acoustic), ("vad", vad),
                        ("second", crosscheck.recognizer if second_opinion_on() else lambda: None)]:
            f()
            loaded[name] = round(time.time() - t, 1)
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
    return {"second_opinion": second_opinion_on(), "loaded": loaded}


@app.get("/api/warm")
def warm_up():
    # a serverless instance only runs while it answers a request, so the page asks
    # for this as it opens and the models load while the visitor reads
    prefetch()
    return {"loaded": loaded}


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
        segments = whisper_segments(x, model)
        text = " ".join(t for _, _, t in segments)
    return {"name": name, "model": model, "transcript": text,
            "segments": [[round(a, 2), round(b, 2), t] for a, b, t in segments],
            "duration": round(len(x) / SR, 3), "seconds": round(time.time() - t, 2)}


@app.post("/api/check")
def run_check(
    audio: UploadFile | None = File(None),
    sample: str = Form(""),
    transcript: str = Form(""),
    model: str = Form("base.en"),
    segments: str = Form(""),
):
    check_model(model)
    src, name = audio_source(audio, sample)
    # Whisper's own segment times, when the transcript is Whisper's unedited,
    # keep the alignment of long recordings on track (check() ignores them otherwise)
    try:
        segs = [(float(a), float(b), str(t)) for a, b, t in json.loads(segments)] if segments else None
    except (ValueError, TypeError):
        segs = None
    with lock:
        try:
            r = check(src, transcript.strip() or None, model, segments=segs)
        except ValueError as e:
            raise HTTPException(422, str(e))
    r["name"] = name
    return r


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
