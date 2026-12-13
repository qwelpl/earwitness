import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = Path(os.environ.get("EARWITNESS_MODELS", Path(__file__).resolve().parent.parent / "models"))
FRAME = 320  # wav2vec2 hop, 20 ms at 16 kHz

FILES = [
    ("Xenova/wav2vec2-base-960h", "onnx/model_q4.onnx", "wav2vec2_q4.onnx"),
    ("Xenova/wav2vec2-base-960h", "vocab.json", "vocab.json"),
    ("onnx-community/silero-vad", "onnx/model.onnx", "silero_vad.onnx"),
]


def fetch(verbose=False):
    """Downloads the two ONNX models (about 92 MB) into MODELS if missing."""
    from huggingface_hub import hf_hub_download
    MODELS.mkdir(parents=True, exist_ok=True)
    for repo, name, dst in FILES:
        if (MODELS / dst).exists():
            if verbose:
                print("have", dst)
            continue
        shutil.copy(hf_hub_download(repo, name), MODELS / dst)
        if verbose:
            print("got", dst)


def _session(name):
    if not (MODELS / name).exists():
        fetch()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(MODELS / name), opts, providers=["CPUExecutionProvider"])


class Acoustic:
    """wav2vec2-base-960h CTC head. Character vocab, 20 ms frames."""

    def __init__(self):
        self.sess = _session("wav2vec2_q4.onnx")
        self.vocab = json.loads((MODELS / "vocab.json").read_text())
        self.inv = {v: k for k, v in self.vocab.items()}
        self.blank = self.vocab["<pad>"]

    def log_probs(self, x, chunk_s=30, pad_s=1):
        # Long inputs go through in overlapping windows; attention cost is
        # quadratic and the model was trained on short utterances anyway.
        sr = 16000
        n_frames = len(x) // FRAME
        if len(x) <= (chunk_s + pad_s) * sr:
            return self._run(x)[:n_frames]
        out = []
        step = chunk_s * sr
        pad = pad_s * sr
        for start in range(0, len(x), step):
            a = max(0, start - pad)
            b = min(len(x), start + step + pad)
            lp = self._run(x[a:b])
            skip = (start - a) // FRAME
            keep = min(step, len(x) - start) // FRAME
            out.append(lp[skip:skip + keep])
        lp = np.concatenate(out)
        if len(lp) < n_frames:
            lp = np.concatenate([lp, np.repeat(lp[-1:], n_frames - len(lp), 0)])
        return lp[:n_frames]

    def _run(self, x):
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        logits = self.sess.run(None, {"input_values": x[None].astype(np.float32)})[0][0]
        logits = logits - logits.max(-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(-1, keepdims=True))

    def greedy(self, lp):
        ids = lp.argmax(-1)
        out, prev = [], -1
        for i in ids:
            if i != prev and i != self.blank:
                out.append(self.inv[int(i)])
            prev = i
        return "".join(out).replace("|", " ").strip()


class Vad:
    """Silero VAD v5. Returns one speech probability per 32 ms window."""

    WIN = 512
    CTX = 64

    def __init__(self):
        self.sess = _session("silero_vad.onnx")

    def probs(self, x):
        state = np.zeros((2, 1, 128), np.float32)
        ctx = np.zeros(self.CTX, np.float32)
        sr = np.array(16000, np.int64)
        n = len(x) // self.WIN
        out = np.zeros(n, np.float32)
        for i in range(n):
            win = x[i * self.WIN:(i + 1) * self.WIN]
            inp = np.concatenate([ctx, win])[None]
            p, state = self.sess.run(None, {"input": inp, "state": state, "sr": sr})
            out[i] = p[0, 0]
            ctx = win[-self.CTX:]
        return out

    @staticmethod
    def at(probs, t0, t1, lag=0.15):
        # Silero is causal and rises a beat after speech starts, so read it late
        # or the first word after every pause looks voiceless.
        a = int((t0 + lag) * 16000 / Vad.WIN)
        b = max(a + 1, int(np.ceil((t1 + lag) * 16000 / Vad.WIN)))
        seg = probs[a:b]
        return float(seg.mean()) if len(seg) else 0.0
