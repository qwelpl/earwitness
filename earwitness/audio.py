import wave

import numpy as np

SR = 16000


def _wav(path_or_file):
    """16-bit PCM WAV via the standard library, or None if it's anything else."""
    if isinstance(path_or_file, str):
        with open(path_or_file, "rb") as f:
            return _wav(f)
    f = path_or_file
    pos = f.tell()
    if f.read(4) != b"RIFF":
        f.seek(pos)
        return None
    f.seek(pos)
    try:
        with wave.open(f) as w:
            if w.getsampwidth() != 2:
                raise wave.Error
            sr, ch = w.getframerate(), w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    except wave.Error:
        f.seek(pos)
        return None
    x = x.reshape(-1, ch).mean(1)
    if sr != SR:
        n = int(len(x) * SR / sr)
        x = np.interp(np.arange(n) * sr / SR, np.arange(len(x)), x).astype(np.float32)
    return x


def load(path_or_file):
    """Decode audio into 16 kHz mono float32. WAV needs nothing extra; other
    formats go through ffmpeg (PyAV), which the hosted demo leaves out."""
    x = _wav(path_or_file)
    if x is not None:
        if not len(x):
            raise ValueError("no audio stream found")
        return x
    try:
        import av
        container = av.open(path_or_file)
    except ImportError:
        raise ValueError("couldn't read that file; try a WAV")
    except Exception:
        raise ValueError("couldn't read that file as audio")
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
