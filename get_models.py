"""Downloads the two ONNX models (about 92 MB) into ./models."""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

out = Path(__file__).parent / "models"
out.mkdir(exist_ok=True)

files = [
    ("Xenova/wav2vec2-base-960h", "onnx/model_q4.onnx", "wav2vec2_q4.onnx"),
    ("Xenova/wav2vec2-base-960h", "vocab.json", "vocab.json"),
    ("onnx-community/silero-vad", "onnx/model.onnx", "silero_vad.onnx"),
]
for repo, name, dst in files:
    if (out / dst).exists():
        print("have", dst)
        continue
    shutil.copy(hf_hub_download(repo, name), out / dst)
    print("got", dst)
