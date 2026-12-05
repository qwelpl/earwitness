import av
import numpy as np

SR = 16000


def load(path_or_file):
    """Decode anything ffmpeg can read into 16 kHz mono float32."""
    container = av.open(path_or_file)
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
    chunks = []
    for frame in container.decode(audio=0):
        for f in resampler.resample(frame):
            chunks.append(f.to_ndarray().reshape(-1))
    for f in resampler.resample(None):
        chunks.append(f.to_ndarray().reshape(-1))
    container.close()
    if not chunks:
        raise ValueError("no audio stream found")
    return np.concatenate(chunks).astype(np.float32)


def peaks(x, n=1200):
    """Min/max envelope for drawing a waveform."""
    if len(x) < n:
        n = max(len(x), 1)
    edges = np.linspace(0, len(x), n + 1).astype(int)
    lo = np.array([x[a:b].min() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
    hi = np.array([x[a:b].max() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
    return np.round(lo, 3).tolist(), np.round(hi, 3).tolist()
