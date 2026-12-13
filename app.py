# Entrypoint for the hosted demo on Vercel (deployed with deploy/vercel.sh).
# Locally, run earwitness.server with uvicorn instead.
import os

# The ONNX models ship in the bundle. Only /tmp is writable, so Whisper's
# download cache goes there, and small.en is left out because it wouldn't fit.
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("EARWITNESS_WHISPER", "tiny.en,base.en")
os.environ.setdefault("EARWITNESS_LAZY", "1")

from earwitness.server import app  # noqa: E402,F401
