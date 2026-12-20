"""Background score for the demo video, synthesised from scratch so there's no licensing question.

Reads out/timing.json (where each part starts) and out/segs.json (where the app's own
audio plays), writes out/music.wav the same length as the video. The music ducks under
speech and keeps playing through the app's silent stretches.
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
BPM = 88
BEAT = 60 / BPM
BAR = 4 * BEAT
OUT = Path(__file__).parent / "out"

# D minor: Dm, Bb, F, C, two bars each
CHORDS = [[50, 53, 57], [46, 50, 53], [53, 57, 60], [48, 52, 55]]
ROOTS = [38, 34, 41, 36]

# how busy the music is in each part: pad, sub, arpeggio, drums
LEVELS = {
    "intro": (0.8, 0.6, 0.6, 0.0),
    "cold": (0.7, 0.0, 0.0, 0.0),
    "title": (1.0, 0.8, 0.8, 0.0),
    "problem": (0.8, 0.6, 0.3, 0.0),
    "stakes": (0.9, 0.9, 0.6, 0.0),
    "landscape": (0.9, 0.8, 0.8, 0.5),
    "transcribe": (0.7, 0.5, 0.5, 0.0),
    "check": (0.7, 0.5, 0.5, 0.0),
    "how": (0.9, 0.9, 0.9, 0.6),
    "versus": (1.0, 1.0, 1.0, 1.0),
    "results": (1.0, 1.0, 1.0, 1.0),
    "real": (0.7, 0.5, 0.4, 0.0),
    "end": (1.0, 0.9, 0.7, 0.0),
}

# moments that get a low hit: (part, seconds into it)
HITS = [("intro", 9.7), ("cold", 6.6), ("problem", 38.6), ("stakes", 5.2), ("how", 18.0)]


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def lowpass(x, cut):
    return sosfilt(butter(2, cut, fs=SR, output="sos"), x)


def env(n, attack, release):
    e = np.ones(n)
    a, r = int(attack * SR), int(release * SR)
    if a:
        e[:a] = np.linspace(0, 1, a)
    if r:
        e[-r:] *= np.linspace(1, 0, r)
    return e


def smooth(curve, secs):
    # one-pole smoothing so level changes glide instead of click
    k = 1 - np.exp(-1 / (secs * SR))
    return sosfilt(np.array([[k, 0, 0, 1, -(1 - k), 0]]), curve)


def pad(n_samples):
    out = np.zeros((2, n_samples))
    t = np.arange(int(2 * BAR * SR)) / SR
    step = len(t)
    rng = np.random.default_rng(3)
    for i, start in enumerate(range(0, n_samples, step)):
        chord = CHORDS[i % 4]
        seg = np.zeros((2, step))
        for note in chord + [chord[0] + 12]:
            for ch, detune in enumerate((-0.07, 0.07)):
                f = hz(note + detune)
                ph = rng.uniform(0, 2 * np.pi)
                # a soft saw: a few harmonics falling off fast
                seg[ch] += sum(np.sin(2 * np.pi * f * k * t + ph * k) / k ** 1.6 for k in range(1, 6))
        seg *= env(step, 1.4, 1.6) * 0.05
        end = min(n_samples, start + step + int(1.2 * SR))
        tail = end - start
        if tail > step:
            seg = np.concatenate([seg, np.zeros((2, tail - step))], axis=1)
        out[:, start:end] += seg[:, : end - start]
    return np.stack([lowpass(c, 1400) for c in out])


def sub(n_samples):
    out = np.zeros(n_samples)
    for bar in range(int(n_samples / SR / BAR) + 1):
        root = ROOTS[(bar // 2) % 4]
        for beat in (0, 2.5):
            s = int((bar * BAR + beat * BEAT) * SR)
            n = int(1.4 * BEAT * SR)
            if s >= n_samples:
                break
            t = np.arange(n) / SR
            note = np.sin(2 * np.pi * hz(root) * t) * np.exp(-t * 2.2) * env(n, 0.01, 0.1)
            out[s : s + n] += note[: n_samples - s] * 0.22
    return np.stack([out, out])


def arp(n_samples):
    out = np.zeros((2, n_samples))
    pattern = [0, 1, 2, 3, 2, 1, 2, 0]
    for i in range(int(n_samples / SR / (BEAT / 2)) + 1):
        bar = int(i * BEAT / 2 / BAR)
        chord = CHORDS[(bar // 2) % 4]
        notes = chord + [chord[0] + 12]
        note = notes[pattern[i % 8]] + 12
        s = int(i * BEAT / 2 * SR)
        n = int(0.9 * SR)
        if s >= n_samples:
            break
        t = np.arange(n) / SR
        f = hz(note)
        tone = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.exp(-t * 6)
        tone *= env(n, 0.003, 0.05) * (0.07 if i % 2 == 0 else 0.05)
        pan = 0.5 + 0.3 * np.sin(i * 0.7)
        end = min(n_samples, s + n)
        out[0, s:end] += tone[: end - s] * (1 - pan) * 2
        out[1, s:end] += tone[: end - s] * pan * 2
    # a quiet echo, a dotted eighth later
    d = int(0.75 * BEAT * SR)
    echo = np.zeros_like(out)
    echo[0, d:] = out[1, :-d] * 0.35
    echo[1, d:] = out[0, :-d] * 0.35
    return out + echo


def drums(n_samples):
    out = np.zeros(n_samples)
    rng = np.random.default_rng(7)
    for b in range(int(n_samples / SR / BEAT) + 1):
        s = int(b * BEAT * SR)
        if s >= n_samples:
            break
        if b % 2 == 0:
            n = int(0.35 * SR)
            t = np.arange(n) / SR
            f = 50 + 70 * np.exp(-t * 30)
            kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) * 0.3
            out[s : s + n] += kick[: n_samples - s]
        # soft hat on the off-beat
        h = s + int(BEAT / 2 * SR)
        n = int(0.06 * SR)
        if h + n < n_samples:
            hat = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 60) * 0.035
            out[h : h + n] += hat
    out = out - lowpass(out, 40)  # keep the kick out of the rumble
    return np.stack([out, out])


def hit(n_samples, at):
    out = np.zeros(n_samples)
    rng = np.random.default_rng(11)
    for a in at:
        s = int(a * SR)
        n = int(2.5 * SR)
        if s >= n_samples:
            continue
        t = np.arange(n) / SR
        f = 70 * np.exp(-t * 1.2) + 32
        boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.6) * 0.38
        noise = lowpass(rng.standard_normal(n), 900) * np.exp(-t * 4) * 0.05
        x = (boom + noise) * env(n, 0.005, 0.3)
        out[s : s + n] += x[: n_samples - s]
    return np.stack([out, out])


def speaking(path, start, dur, step=0.1):
    # True for each 100 ms of the clip where someone is audible
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        w.setpos(int(start * sr))
        raw = w.readframes(int(dur * sr))
    x = np.frombuffer(raw, np.int16).astype(float) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    win = int(step * sr)
    x = x[: len(x) // win * win].reshape(-1, win)
    return 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9) > -40


def rms_db(path, start, dur):
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        w.setpos(int(start * sr))
        raw = w.readframes(int(dur * sr))
    x = np.frombuffer(raw, np.int16).astype(float) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    # loudest 100 ms window, skipping the first 0.3 s so a word clipped at the edge doesn't count
    win = sr // 10
    x = x[int(0.3 * sr) :]
    x = x[: len(x) // win * win].reshape(-1, win)
    if not len(x):
        return -120.0
    return 20 * np.log10(np.sqrt(np.mean(x ** 2, axis=1)).max() + 1e-9)


def main():
    timing = json.loads((OUT / "timing.json").read_text())
    segs = json.loads((OUT / "segs.json").read_text())
    start = {p["part"]: p["start"] for p in timing}
    # hit and drop times are in scene time; slowed scenes play them later
    slow = {p["part"]: p.get("stretch", 1) for p in timing}
    total = timing[-1]["end"]
    n = int(total * SR)

    # per-layer level curves following the parts, crossfaded over a second
    curves = np.zeros((4, n))
    for p in timing:
        a, b = int(p["start"] * SR), int(p["end"] * SR)
        for k, v in enumerate(LEVELS.get(p["part"], (0.8, 0.6, 0.5, 0))):
            curves[k, a:b] = v
    curves = np.stack([smooth(c, 0.6) for c in curves])

    layers = [pad(n), sub(n), arp(n), drums(n)]
    mix = sum(layer * curves[k] for k, layer in enumerate(layers))
    mix += hit(n, [start[p] + t * slow[p] for p, t in HITS if p in start])

    # duck under the app's audio, but not under its silences
    gain = np.ones(n)
    for s in segs:
        for i, on in enumerate(speaking(s["file"], s["from"], s["dur"])):
            if not on:
                continue
            a = int((s["at"] + i * 0.1) * SR)
            lo, hi = max(0, a - int(0.25 * SR)), min(n, a + int(0.5 * SR))
            gain[lo:hi] = np.minimum(gain[lo:hi], 0.18)
    gain = smooth(gain, 0.12)

    fade = np.ones(n)
    fade[: int(1.5 * SR)] = np.linspace(0, 1, int(1.5 * SR))
    fade[-int(3 * SR) :] = np.linspace(1, 0, int(3 * SR))
    mix *= gain * fade

    peak = np.abs(mix).max()
    mix *= 0.5 / peak  # mixed under the app audio at about -6 dBFS peak
    pcm = (np.clip(mix.T, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(OUT / "music.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"music.wav {total:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
