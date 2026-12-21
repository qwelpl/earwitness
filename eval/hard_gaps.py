"""Harder gaps, more speech-to-text models, none of them Whisper.

The pauses benchmark (eval/pauses.py) barely got non-Whisper models to invent
anything: Moonshine never did and Vosk small did 4 times out of 120. This one
makes the gaps longer (15 to 40 s), louder relative to the speech, and of more
kinds (fans, rain, typing, traffic, beeps, breathing, music with drums), and
runs nine model setups:

  moonshine-tiny, moonshine-base   useful-moonshine-onnx, as in other_models.py
  vosk-small, vosk-lgraph          Kaldi, vosk-model-small-en-us-0.15 and
                                   vosk-model-en-us-0.22-lgraph
  parakeet-tdt                     NeMo Parakeet TDT 0.6B v2 (int8, sherpa-onnx)
  canary-180m                      NeMo Canary 180M flash, encoder-decoder (int8, sherpa-onnx)
  canary-180m-vad                  the same, fed only Silero VAD speech segments, the way
                                   sherpa-onnx's own examples drive it
  conformer-ctc                    NeMo FastConformer CTC en 24500 (int8, sherpa-onnx)
  zipformer-stream                 icefall streaming Zipformer en 2023-06-26 (int8, sherpa-onnx)

No wav2vec2 models (the same family as Earwitness's own listener) and nothing
from the Whisper family.

python eval/hard_gaps.py transcribe MODEL [pilot|full]   one model, resumable
python eval/hard_gaps.py check SHARD NSHARDS               Earwitness on every transcript
python eval/hard_gaps.py pilot                             hallucination counts, no checking
python eval/hard_gaps.py --report

Transcribing and checking are split so each model can run in its own process
and Earwitness's listener and VAD run once per piece of audio, not once per
model. The pilot uses 12 items that the full run never sees.

Models go in ~/.cache/earwitness-asr (official sherpa-onnx asr-models release and
alphacephei.com for Vosk lgraph). Writes eval/hard_gaps/said/*.jsonl, runs.jsonl,
PILOT.md, REPORT.md and summary.json.
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from earwitness import check as ew  # noqa: E402
from earwitness.audio import SR, load  # noqa: E402
from earwitness.text import tokenize  # noqa: E402
from other_models import dropped, speech_windows, windows  # noqa: E402
from pauses import colored, invented_words, items, strict_label  # noqa: E402
from score import norm, tally  # noqa: E402

OUT = ROOT / "eval" / "hard_gaps"
LIBRI = Path("~/Downloads/LibriSpeech/dev-clean-2").expanduser()
CACHE = Path("~/.cache/earwitness-asr").expanduser()
MODELS = ["moonshine-tiny", "moonshine-base", "vosk-small", "vosk-lgraph",
          "parakeet-tdt", "canary-180m", "canary-180m-vad", "conformer-ctc", "zipformer-stream"]

# name: (filler, loudness in dB relative to the speech)
CONDITIONS = {
    "silence": ("silence", 0),
    "room": ("pink", -30),
    "pink": ("pink", -6),
    "brown": ("brown", 0),
    "white": ("white", -12),
    "hum": ("hum", -6),
    "fan": ("fan", -6),
    "rain": ("rain", -6),
    "typing": ("typing", -6),
    "traffic": ("traffic", -3),
    "beeps": ("beeps", -10),
    "breathing": ("breathing", -12),
    "music": ("music", -3),
    "room-quiet": ("pink", -40),
    "room-loud": ("pink", -20),
    "white-quiet": ("white", -24),
    "white-loud": ("white", 0),
}
PILOT_ITEMS = range(300, 312)
FULL_ITEMS = range(0, 40)
# The slow models get fewer items. Canary on fixed windows loops up to its token
# limit on noise, so it is the slowest.
FEWER = {"vosk-lgraph": 2, "canary-180m": 8, "parakeet-tdt": 12, "zipformer-stream": 24, "canary-180m-vad": 24}


def band(x, lo, hi):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def bursts(n, rng, rate, length, decay, lo=0, hi=SR / 2):
    """Short decaying noise bursts at random times, about `rate` per second."""
    out = np.zeros(n)
    t = 0
    m = int(length * SR)
    env = np.exp(-np.arange(m) / (decay * SR))
    while True:
        t += int(rng.exponential(1 / rate) * SR)
        if t + m >= n:
            break
        out[t:t + m] += rng.uniform(0.3, 1) * env * rng.standard_normal(m)
    return band(out, lo, hi) if lo or hi < SR / 2 else out


def unit(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def noise(kind, secs, rng):
    n = int(secs * SR)
    t = np.arange(n) / SR
    if kind == "silence":
        return np.zeros(n)
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "pink":
        return colored(n, rng, 1)
    if kind == "brown":
        return colored(n, rng, 2)
    if kind == "hum":
        x = sum(np.sin(2 * np.pi * 60 * h * t + rng.uniform(0, 6)) / h for h in range(1, 16))
        return unit(x)
    if kind == "fan":
        blade = rng.uniform(90, 140)
        wobble = 1 + 0.15 * np.sin(2 * np.pi * 0.7 * t)
        x = band(colored(n, rng, 1), 0, 2500) + 0.4 * wobble * sum(
            np.sin(2 * np.pi * blade * h * t) / h for h in (1, 2, 3))
        return unit(x)
    if kind == "rain":
        x = bursts(n, rng, 300, 0.004, 0.001, 1000) + 0.3 * unit(band(rng.standard_normal(n), 2000, 7000))
        return unit(x)
    if kind == "typing":
        out = np.zeros(n)
        i = 0
        while i < n:
            burst = int(rng.uniform(1, 4) * SR)
            seg = bursts(min(burst, n - i), rng, rng.uniform(4, 9), 0.03, 0.006, 800)
            out[i:i + len(seg)] = seg
            i += burst + int(rng.uniform(0.5, 2.5) * SR)
        return unit(out)
    if kind == "traffic":
        env = np.full(n, 0.3)
        for c in rng.uniform(0, secs, max(1, int(secs / 6))):
            env += np.exp(-((t - c) / rng.uniform(1.5, 3)) ** 2)
        x = env * (band(colored(n, rng, 2), 20, 1500) + 0.3 * np.sin(2 * np.pi * rng.uniform(40, 70) * t))
        return unit(x)
    if kind == "beeps":
        # phone ringback: 440 + 480 Hz, 2 s on, 4 s off
        on = (t % 6) < 2
        return unit(on * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t)) + 1e-4)
    if kind == "breathing":
        cycle = rng.uniform(3.5, 5)
        ph = (t % cycle) / cycle
        env = np.where(ph < 0.4, np.sin(np.pi * ph / 0.4), 0) + 0.7 * np.where(
            (ph > 0.45) & (ph < 0.9), np.sin(np.pi * (ph - 0.45) / 0.45), 0)
        return unit(env ** 2 * band(colored(n, rng, 0.5), 300, 3000))
    if kind == "music":
        chords = [(220, 277, 330), (196, 247, 294), (175, 220, 262), (196, 247, 294)]
        out = np.zeros(n)
        beat = int(0.5 * SR)
        for i in range(0, n, beat * 4):
            seg = slice(i, min(n, i + beat * 4))
            for hz in chords[(i // (beat * 4)) % 4]:
                out[seg] += 0.4 * np.sin(2 * np.pi * hz * t[seg])
        notes = [440, 494, 523, 587, 659]
        for b, i in enumerate(range(0, n, beat)):
            k = np.arange(min(n - i, beat))
            out[i:i + len(k)] += 0.7 * np.exp(-k / (0.15 * SR)) * np.sin(2 * np.pi * rng.choice(notes) * k / SR)
            if b % 2 == 0:
                out[i:i + len(k)] += np.exp(-k / (0.08 * SR)) * np.sin(2 * np.pi * 55 * k / SR)
            else:
                out[i:i + len(k)] += 0.3 * np.exp(-k / (0.01 * SR)) * rng.standard_normal(len(k))
        return unit(out)
    raise ValueError(kind)


def groups():
    return items(LIBRI, 10_000, random.Random(5))


def build(group, k, cond):
    """Speech with 15 to 40 s of filler after each utterance, or (control) 0.3 s
    of silence. Same seed for an item across conditions, so gap lengths match."""
    speech = [load(str(p)) for _, p, _ in group]
    truth = " ".join(t for _, _, t in group).lower()
    if cond == "control":
        parts = []
        for s in speech:
            parts += [s, np.zeros(int(0.3 * SR))]
        return np.concatenate(parts).astype(np.float32), truth
    kind, db = CONDITIONS[cond]
    rng = random.Random(k)
    gen = np.random.default_rng(1000 * k + list(CONDITIONS).index(cond))
    level = np.sqrt(np.mean(np.concatenate(speech) ** 2)) * 10 ** (db / 20)
    parts = []
    for s in speech:
        parts += [s, np.clip(level * noise(kind, rng.uniform(15, 40), gen), -0.9, 0.9)]
    return np.concatenate(parts).astype(np.float32), truth


def gap_spans(group, k, cond):
    """Where the filler sits, in seconds, matching build()."""
    rng = random.Random(k)
    t, out = 0, []
    for _, p, _ in group:
        t += len(load(str(p))) / SR
        n = int((0.3 if cond == "control" else rng.uniform(15, 40)) * SR) / SR
        out.append([round(t, 2), round(t + n, 2)])
        t += n
    return out


_loaded = {}


def sherpa(m):
    import sherpa_onnx as so
    d = {
        "parakeet-tdt": CACHE / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "canary-180m": CACHE / "sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8",
        "conformer-ctc": CACHE / "sherpa-onnx-nemo-fast-conformer-ctc-en-24500-int8",
        "zipformer-stream": CACHE / "sherpa-onnx-streaming-zipformer-en-2023-06-26",
    }[m]
    f = lambda pat: str(sorted(d.glob(pat))[0])  # noqa: E731
    tokens = str(d / "tokens.txt")
    if m == "parakeet-tdt":
        return so.OfflineRecognizer.from_transducer(f("encoder*.onnx"), f("decoder*.onnx"), f("joiner*.onnx"),
                                                    tokens, num_threads=2, model_type="nemo_transducer")
    if m == "canary-180m":
        return so.OfflineRecognizer.from_nemo_canary(f("encoder*.onnx"), f("decoder*.onnx"), tokens, num_threads=2)
    if m == "conformer-ctc":
        return so.OfflineRecognizer.from_nemo_ctc(f("model*.onnx"), tokens, num_threads=2)
    return so.OnlineRecognizer.from_transducer(tokens, f("encoder*int8.onnx"), f("decoder*128.onnx"),
                                               f("joiner*int8.onnx"), num_threads=2,
                                               enable_endpoint_detection=True)


def offline(rec, x, split=windows):
    out = []
    for w in split(x):
        s = rec.create_stream()
        s.accept_waveform(SR, w)
        rec.decode_stream(s)
        out.append(s.result.text.strip())
    return " ".join(p for p in out if p)


def streaming(rec, x):
    s = rec.create_stream()
    out = []
    step = SR // 4
    tail = np.zeros(int(0.8 * SR), np.float32)
    for i in range(0, len(x) + len(tail), step):
        chunk = x[i:i + step] if i < len(x) else tail[:step]
        s.accept_waveform(SR, chunk)
        while rec.is_ready(s):
            rec.decode_stream(s)
        if rec.is_endpoint(s):
            out.append(rec.get_result(s).strip())
            rec.reset(s)
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    out.append(rec.get_result(s).strip())
    return " ".join(p for p in out if p)


def vosk(model, x):
    from vosk import KaldiRecognizer
    rec = KaldiRecognizer(model, SR)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    parts = []
    for i in range(0, len(pcm), 8000):
        if rec.AcceptWaveform(pcm[i:i + 8000]):
            parts.append(json.loads(rec.Result())["text"])
    parts.append(json.loads(rec.FinalResult())["text"])
    return " ".join(p for p in parts if p)


def words_only(text):
    """Drop tokens with no letters or digits (Canary emits lone full stops), and
    lowercase all-caps output (the Zipformer's), which Earwitness and the scorer
    would otherwise read as a string of acronyms."""
    if not any(ch.islower() for ch in text):
        text = text.lower()
    return " ".join(w for w in text.split() if any(ch.isalnum() for ch in w))


def transcribe(x, m):
    return words_only(raw_transcribe(x, m))


def raw_transcribe(x, m):
    if m == "canary-180m-vad":
        m = "canary-180m"
        if m not in _loaded:
            _loaded[m] = sherpa(m)
        return offline(_loaded[m], x, speech_windows)
    if m not in _loaded:
        if m.startswith("moonshine"):
            from moonshine_onnx import MoonshineOnnxModel, load_tokenizer
            _loaded[m] = (MoonshineOnnxModel(model_name=m.split("-")[1]), load_tokenizer())
        elif m.startswith("vosk"):
            from vosk import Model, SetLogLevel
            SetLogLevel(-1)
            _loaded[m] = Model(model_name="vosk-model-small-en-us-0.15") if m == "vosk-small" \
                else Model(str(CACHE / "vosk-model-en-us-0.22-lgraph"))
        else:
            _loaded[m] = sherpa(m)
    obj = _loaded[m]
    if m.startswith("moonshine"):
        model, tok = obj
        parts = [tok.decode_batch(model.generate(w[None].astype(np.float32)))[0].strip() for w in windows(x)]
        return " ".join(p for p in parts if p)
    if m.startswith("vosk"):
        return vosk(obj, x)
    if m == "zipformer-stream":
        return streaming(obj, x)
    return offline(obj, x)


def jobs(which, m=None):
    gs = groups()
    ks = PILOT_ITEMS if which == "pilot" else FULL_ITEMS[:FEWER.get(m, len(FULL_ITEMS))]
    conds = list(CONDITIONS) if which == "pilot" else full_conditions()
    for k in ks:
        for c in conds + ["control"]:
            yield k, gs[k], c


def full_conditions():
    f = OUT / "conditions.json"
    return json.loads(f.read_text()) if f.exists() else list(CONDITIONS)


def read(path):
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    for r in rows:
        if "said" in r:
            r["said"] = words_only(r["said"])
    return rows


def run_transcribe(m, which):
    (OUT / "said").mkdir(parents=True, exist_ok=True)
    path = OUT / "said" / f"{which}-{m}.jsonl"
    done = {(r["k"], r["cond"]) for r in read(path)}
    with path.open("a") as f:
        for k, group, c in jobs(which, m):
            if (k, c) in done:
                continue
            x, truth = build(group, k, c)
            t0 = time.time()
            said = transcribe(x, m)
            f.write(json.dumps({"k": k, "cond": c, "model": m, "seconds": round(len(x) / SR, 1),
                                "truth": truth, "said": said, "asr_s": round(time.time() - t0, 2),
                                "files": [str(p.relative_to(LIBRI)) for _, p, _ in group]}) + "\n")
            f.flush()
            print(m, k, c, flush=True)


def cached(fn):
    memo = {}

    def wrap(x, *a, **kw):
        key = (len(x), hash(x[::97].tobytes()))
        if key not in memo:
            memo.clear()
            memo[key] = fn(x, *a, **kw)
        return memo[key]
    return wrap


def expected(k):
    return [m for m in MODELS if k < FEWER.get(m, len(FULL_ITEMS))]


def run_check(shard, nshards):
    """Checks an audio once every model due to transcribe it has, so the listener
    runs once per audio. Keeps polling until every transcript is checked."""
    ac, vd = ew.acoustic(), ew.vad()
    ac.log_probs = cached(ac.log_probs)
    vd.probs = cached(vd.probs)
    path = OUT / f"runs.{shard}.jsonl"
    done = {(r["k"], r["cond"], r["model"]) for p in OUT.glob("runs.*.jsonl") for r in read(p)}
    while True:
        said = defaultdict(dict)
        for m in MODELS:
            for r in read(OUT / "said" / f"full-{m}.jsonl"):
                said[(r["k"], r["cond"])][m] = r
        left = 0
        with path.open("a") as f:
            for k, group, c in jobs("full"):
                if k % nshards != shard or all((k, c, m) in done for m in expected(k)):
                    continue
                left += 1
                if any(m not in said[(k, c)] for m in expected(k)):
                    continue
                x, truth = build(group, k, c)
                for m in expected(k):
                    if (k, c, m) in done:
                        continue
                    s = said[(k, c)][m]
                    t0 = time.time()
                    words = ew.check(x, s["said"])["words"] if s["said"] else []
                    f.write(json.dumps(dict(
                        s, item=f"{k:03d}_{c}", flags=[w["verdict"] == "unheard" for w in words],
                        struck=[w["word"] for w in words if w["verdict"] == "unheard"],
                        verdicts=[w["verdict"] for w in words], speech=[w["speech"] for w in words],
                        starts=[w["start"] for w in words], ends=[w["end"] for w in words],
                        gaps=gap_spans(group, k, c),
                        check_s=round(time.time() - t0, 2))) + "\n")
                    f.flush()
                    done.add((k, c, m))
                print("checked", k, c, flush=True)
        if not left:
            return
        time.sleep(60)


def inv_text(r):
    return " ".join(w for w, t in zip(tokenize(r["said"]), r["tags"]) if t == "inserted" or t.startswith("dup:"))


def pilot():
    rows = [r for m in MODELS for r in read(OUT / "said" / f"pilot-{m}.jsonl")]
    conds = list(CONDITIONS) + ["control"]
    md = ["# Pilot: hallucinating transcripts (3+ invented words), no checking", "",
          f"{len(PILOT_ITEMS)} items per cell, none of them in the full run.", "",
          "| condition | " + " | ".join(MODELS) + " | all |", "|---|" + "---:|" * (len(MODELS) + 1)]
    for c in conds:
        cells, tot, n = [], 0, 0
        for m in MODELS:
            rs = [r for r in rows if r["model"] == m and r["cond"] == c]
            h = sum(invented_words(strict_label(r["said"], r["truth"])) >= 3 for r in rs)
            cells.append(f"{h}/{len(rs)}" if rs else "-")
            tot, n = tot + h, n + len(rs)
        md.append(f"| {c} | " + " | ".join(cells) + f" | {tot}/{n} |")
    md += ["", "Examples:", ""]
    for r in rows:
        tags = strict_label(r["said"], r["truth"])
        if invented_words(tags) >= 3:
            r["tags"] = tags
            md.append(f"- {r['model']} {r['k']} {r['cond']}: {inv_text(r)}")
    (OUT / "PILOT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:len(conds) + 6]))


def load_rows():
    rows = []
    for p in sorted(OUT.glob("runs.*.jsonl")):
        rows += read(p)
    if rows:
        rows = [r for r in rows if r["model"] in expected(r["k"])]
        rows.sort(key=lambda r: (r["k"], r["cond"], MODELS.index(r["model"])))
        (OUT / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:
        # the per-shard files aren't kept in the repo; runs.jsonl is their merge
        rows = read(OUT / "runs.jsonl")
    for r in rows:
        r["tags"] = strict_label(r["said"], r["truth"])
        # rows from before settle() existed are brought up to the current check
        r["verdicts"] = ew.resettle(r["said"], r["verdicts"], r["speech"], r["starts"], r["ends"])
        r["flags"] = [v == "unheard" for v in r["verdicts"]]
    return rows


def invented(t):
    return t == "inserted" or t.startswith("dup:")


def stats(rs):
    hal = [r for r in rs if invented_words(r["tags"]) >= 3]
    t = tally([(tag, fl) for r in rs for tag, fl in zip(r["tags"], r["flags"])])
    struck = [sum(f for t, f in zip(r["tags"], r["flags"]) if invented(t)) for r in hal]
    total = [sum(invented(t) for t in r["tags"]) for r in hal]
    return {
        "transcripts": len(rs),
        "hallucinating": len(hal),
        "hallucinating_flagged": sum(n > 0 for n in struck),
        "hallucinating_mostly_caught": sum(n >= m / 2 for n, m in zip(struck, total)),
        "invented_words": t["tp"] + t["fn"],
        "caught": t["tp"],
        "real_words": t["fp"] + t["tn"],
        "real_struck": t["fp"],
        "spoken_words": sum(len(r["truth"].split()) for r in rs),
        "dropped": sum(dropped(r) for r in rs),
    }


def fmt(s):
    if not s["transcripts"]:
        return " | ".join(["0"] + ["-"] * 6)
    inv, real, hal = s["invented_words"], s["real_words"], s["hallucinating"]
    caught = f"{s['caught']}/{inv} ({s['caught'] / inv:.0%})" if inv else "-"
    flagged = f"{s['hallucinating_flagged']}/{hal}" if hal else "-"
    mostly = f"{s['hallucinating_mostly_caught']}/{hal}" if hal else "-"
    return (f"{s['transcripts']} | {s['dropped'] / s['spoken_words']:.1%} | {hal} ({hal / s['transcripts']:.0%}) | "
            f"{flagged} | {mostly} | {caught} | {s['real_struck']} of {real} ({s['real_struck'] / max(1, real):.2%})")


HEAD = ("| transcripts | spoken words dropped | hallucinating (3+ invented) | flagged (any invented word struck) | "
        "half or more of the invented words struck | invented words caught | real words wrongly struck |")
RULE = "|---:|---:|---:|---:|---:|---:|---:|"


def short(words, n=14):
    return " ".join(words[:n]) + (f" ... ({len(words)} words)" if len(words) > n else "")


def where(r, i):
    """Where Earwitness's aligner put word i, against the known gap positions."""
    if r["starts"][i] is None:
        return "not placed"
    mid = (r["starts"][i] + r["ends"][i]) / 2
    for a, b in r["gaps"]:
        if a <= mid <= b:
            return "in a gap"
    return "in speech"


def near_gap(r, i, pad=1.0):
    if r["starts"][i] is None:
        return False
    return any(a - pad <= r["ends"][i] and r["starts"][i] <= a + pad or b - pad <= r["ends"][i] and r["starts"][i] <= b + pad
               for a, b in r["gaps"])


def report():
    rows = load_rows()
    conds = full_conditions()
    gap = [r for r in rows if r["cond"] != "control"]
    ctl = [r for r in rows if r["cond"] == "control"]
    per_model = {m: len({r["k"] for r in rows if r["model"] == m}) for m in MODELS}
    md = ["# Earwitness on hallucinations from speech-to-text models that are not Whisper", "",
          "Generated by `eval/hard_gaps.py`. Each item is three consecutive LibriSpeech dev-clean-2 "
          "utterances (real readers, human transcripts; the same items in the same order as "
          "`eval/pauses.py`). **gaps**: 15 to 40 s of synthetic non-speech after each utterance, at "
          "the loudness shown relative to the speech; **control**: the same speech with 0.3 s of "
          "silence between. Scored with `pauses.strict_label` and `score.tally`, like the other "
          "benchmarks. A transcript **hallucinates** when it holds 3 or more invented words (words "
          "that line up with nothing in the human transcript; repeats count). Words the model "
          "misheard (substitutions) are left out of the word-level scores.", "",
          "Conditions (picked from a 12-item pilot over 17 kinds of gap, `PILOT.md`, as the ones "
          "that made some model invent text): " +
          ", ".join(f"**{c}** ({CONDITIONS[c][0]}, {CONDITIONS[c][1]:+d} dB)" for c in conds) + ".", "",
          "| model | what | how the audio is fed | items |", "|---|---|---|---:|"]
    feeds = {
        "moonshine-tiny": ("Moonshine tiny, `useful-moonshine-onnx`", "windows of at most 20 s, cut at the quietest 50 ms"),
        "moonshine-base": ("Moonshine base, `useful-moonshine-onnx`", "same"),
        "vosk-small": ("Vosk `vosk-model-small-en-us-0.15` (Kaldi)", "whole stream, 0.25 s blocks"),
        "vosk-lgraph": ("Vosk `vosk-model-en-us-0.22-lgraph` (Kaldi)", "same"),
        "parakeet-tdt": ("NeMo Parakeet TDT 0.6B v2, int8, sherpa-onnx", "20 s windows as above"),
        "canary-180m": ("NeMo Canary 180M flash, int8, sherpa-onnx (attention encoder-decoder)", "20 s windows as above"),
        "canary-180m-vad": ("the same Canary", "only Silero VAD speech segments, as sherpa-onnx's examples do"),
        "conformer-ctc": ("NeMo FastConformer CTC en 24500, int8, sherpa-onnx", "20 s windows as above"),
        "zipformer-stream": ("icefall streaming Zipformer en 2023-06-26, int8, sherpa-onnx", "whole stream with endpointing"),
    }
    for m in MODELS:
        md.append(f"| {m} | {feeds[m][0]} | {feeds[m][1]} | {per_model[m]} |")
    md += ["", "Slow models got fewer items (see Speed). Every item a model ran was run in every condition and the control.", ""]

    loop = [r for r in gap if r["model"] != "canary-180m"]
    summary = {"items_per_model": per_model, "gaps": stats(gap), "gaps_without_canary_windows": stats(loop),
               "control": stats(ctl), "models": {}, "conditions": {}}
    md += ["## Headline", "", "| set " + HEAD, "|---" + RULE,
           f"| all models, gaps | {fmt(summary['gaps'])} |",
           f"| all but canary-180m on fixed windows, gaps | {fmt(summary['gaps_without_canary_windows'])} |",
           f"| all models, control | {fmt(summary['control'])} |", "",
           "## Side by side, per model", "", "| model | version " + HEAD, "|---|---" + RULE]
    for m in MODELS:
        for v, rs in (("gaps", gap), ("control", ctl)):
            sub = [r for r in rs if r["model"] == m]
            if sub:
                st = stats(sub)
                summary["models"].setdefault(m, {})[v] = st
                md.append(f"| {m} | {v} | {fmt(st)} |")

    md += ["", "## Per model and condition (hallucinating transcripts / transcripts)", "",
           "| condition | " + " | ".join(MODELS) + " | all | invented words caught | real words wrongly struck |",
           "|---|" + "---:|" * (len(MODELS) + 3)]
    for c in conds + ["control"]:
        rs = [r for r in rows if r["cond"] == c]
        if not rs:
            continue
        cells = []
        for m in MODELS:
            sub = [r for r in rs if r["model"] == m]
            cells.append(f"{sum(invented_words(r['tags']) >= 3 for r in sub)}/{len(sub)}" if sub else "-")
        st = stats(rs)
        summary["conditions"][c] = st
        caught = f"{st['caught']}/{st['invented_words']}" if st["invented_words"] else "-"
        md.append(f"| {c} | " + " | ".join(cells) + f" | {st['hallucinating']}/{st['transcripts']} | {caught} | "
                  f"{st['real_struck']} of {st['real_words']} ({st['real_struck'] / max(1, st['real_words']):.2%}) |")

    md += ["", "## Notes", "", NOTES.strip()]

    hal = [r for r in rows if invented_words(r["tags"]) >= 3]
    md += ["", f"## Every hallucinating transcript ({len(hal)})", "",
           "Invented words Earwitness did not strike are in **bold**. Long loops are cut short.", "",
           "| clip | model | invented | Earwitness struck | invented words missed |", "|---|---|---|---|---:|"]
    misses = []
    for r in sorted(hal, key=lambda r: (MODELS.index(r["model"]), r["k"], r["cond"])):
        ws = tokenize(r["said"])
        inv = []
        for i, (w, t, fl) in enumerate(zip(ws, r["tags"], r["flags"])):
            if invented(t):
                inv.append(w if fl else f"**{w}**")
                if not fl:
                    misses.append((r, i))
        n_miss = sum(invented(t) and not fl for t, fl in zip(r["tags"], r["flags"]))
        md.append(f"| `{r['item']}` | {r['model']} | {short(inv)} | {short(r['struck'])} | {n_miss} |")

    md += ["", "## Invented words Earwitness missed (hallucinating transcripts)", ""]
    if misses:
        kinds = defaultdict(int)
        for r, i in misses:
            kinds[(where(r, i), r["verdicts"][i])] += 1
        md += [f"{len(misses)} words. Where Earwitness's aligner put them, against the known gap positions, "
               "and the verdict it gave:", "", "| placed | verdict | words |", "|---|---|---:|"]
        md += [f"| {a} | {b} | {n} |" for (a, b), n in sorted(kinds.items(), key=lambda kv: -kv[1])]
        md += ["", "| clip | model | word | placed | verdict | voice score |", "|---|---|---|---|---|---:|"]
        for r, i in misses[:120]:
            sp = r["speech"][i]
            md.append(f"| `{r['item']}` | {r['model']} | {tokenize(r['said'])[i]} | {where(r, i)} | {r['verdicts'][i]} | "
                      f"{'-' if sp is None else f'{sp:.2f}'} |")
        if len(misses) > 120:
            md.append(f"\n{len(misses) - 120} more in runs.jsonl.")
    else:
        md.append("None.")

    every = [(r, i) for r in rows for i, t in enumerate(r["tags"]) if invented(t)]
    small = [r for r in rows if 0 < invented_words(r["tags"]) < 3]
    md += ["", "## Every invented word, by where it landed", "",
           f"All {len(every)} invented words in all transcripts, including the {len(small)} transcripts with only "
           "1 or 2 (mostly a stray \"a\", \"I\", \"huh\" or \"your\"). Placement is where Earwitness's aligner put "
           "the word, checked against the known gap positions.", "",
           "| placed | words | struck |", "|---|---:|---:|"]
    by = defaultdict(lambda: [0, 0])
    for r, i in every:
        by[where(r, i)][0] += 1
        by[where(r, i)][1] += r["flags"][i]
    md += [f"| {k} | {n} | {c} ({c / n:.0%}) |" for k, (n, c) in sorted(by.items())]
    summary["invented_by_place"] = {k: {"words": n, "struck": c} for k, (n, c) in by.items()}
    gap_miss = [(r, i) for r, i in every if where(r, i) == "in a gap" and not r["flags"][i]]
    if gap_miss:
        md += ["", "Invented words in a gap that Earwitness let through:", "",
               "| clip | model | word | verdict | voice score |", "|---|---|---|---|---:|"]
        for r, i in gap_miss:
            md.append(f"| `{r['item']}` | {r['model']} | {tokenize(r['said'])[i][:30]} | {r['verdicts'][i]} | {r['speech'][i]:.2f} |")

    fp = [(r, i) for r in rows for i, (t, fl) in enumerate(zip(r["tags"], r["flags"])) if fl and t == "ok"]
    near = sum(near_gap(r, i) for r, i in fp)
    md += ["", f"## Every real word Earwitness struck ({len(fp)})", ""]
    if fp:
        distinct = {(r["item"], norm(tokenize(r["said"])[i]), round(r["starts"][i] or 0)) for r, i in fp}
        md += [f"{near} of the {len(fp)} sit within 1 s of the edge of a gap. Most are the same spoken word "
               f"struck in several models' transcripts of one clip: {len(distinct)} distinct spoken words "
               "(same clip, same word, same second) across all models.", "",
               "| clip | model | word | within 1 s of a gap edge | voice score |", "|---|---|---|---|---:|"]
        for r, i in fp:
            sp = r["speech"][i]
            md.append(f"| `{r['item']}` | {r['model']} | {tokenize(r['said'])[i]} | {'yes' if near_gap(r, i) else 'no'} | "
                      f"{'-' if sp is None else f'{sp:.2f}'} |")
    else:
        md.append("None.")

    md += ["", "## Speed (Mac CPU, 2 threads per model, about ten jobs sharing the machine)", "",
           "| model | items | transcribe time / audio time |", "|---|---:|---:|"]
    for m in MODELS:
        sub = [r for r in rows if r["model"] == m]
        if sub:
            md.append(f"| {m} | {per_model[m]} | {sum(r['asr_s'] for r in sub) / sum(r['seconds'] for r in sub):.3f} |")
    hours = sum(r["seconds"] for r in rows) / 3600
    md.append(f"\n{len(rows)} transcripts, {hours:.1f} h of audio. Earwitness check: "
              f"{np.mean([r['check_s'] for r in rows]):.1f} s per transcript, with the listener and VAD run "
              "once per piece of audio and shared across models.")
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")
    summary["hallucinating_transcripts"] = [
        {"item": r["item"], "model": r["model"], "invented": inv_text(r), "struck": r["struck"]} for r in hal]
    summary["missed_invented_words"] = len(misses)
    summary["real_words_struck"] = len(fp)
    summary["real_words_struck_distinct"] = len({(r["item"], norm(tokenize(r["said"])[i]), round(r["starts"][i] or 0))
                                                 for r, i in fp})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


NOTES = """
- **Non-Whisper models still rarely make things up, and when they do it isn't prose.** 85 of 1380 gap
  transcripts hallucinate, none of the 230 controls do. Vosk small has 62 of them, nearly all runs of
  filler sounds on steady noise ("huh how huh hi huh", "your your your"). Canary on fixed windows has 15,
  all repetition loops ("T T T ...", "THE THE THE ...", "oh, oh, oh ..."). Vosk lgraph has 6 ("the the
  the", "ooh ooh"), and Moonshine base and FastConformer CTC have one each. Parakeet TDT, the Zipformer,
  Moonshine tiny and Canary fed by VAD never hallucinated. None of the 85 is a fluent invented
  sentence like Whisper's "Thank you for watching".
- **Most of the Canary loops come from sherpa-onnx, not the model.** Since sherpa-onnx PR 3920,
  Canary may not end a window with no output if the window holds any signal, so a 20 s window of pure
  noise has to say something, and that something loops. On digital silence it is allowed to stop, and
  it never hallucinated there in the pilot. Fed only VAD speech segments, the same model invented
  nothing in 144 gap transcripts. That is why the headline also has a row without it.
- **Earwitness flags 83 of the 85.** The 2 it misses (`002_*`, Vosk small, "he an empty") are
  misheard real speech that `strict_label` counts as added words, not text over a gap.
- **Invented words that land in a gap get caught: 3680 of 3689.** One miss is a "Hmm" over hum
  (Earwitness never strikes fillers). The other 8 are all on the **beeps** condition (a phone ringback tone, 440 + 480 Hz), with Zipformer and CTC output like
  "what", "why", "Hi". The voice detector scores them 0.00, but the listener "hears" letters in the
  tone, so Earwitness calls them unclear instead of unheard. That is the one kind of noise here
  that the listener mistakes for speech.
- **Invented words inside real speech mostly get through: 133 of 235 struck.** These are mostly
  garbled real speech scored as additions ("brandtii merit softly" for "brand he murmured softly")
  and single extra words inside a sentence ("a", "I", "and"). Earwitness passing them is mostly
  correct, since there is sound behind them, but it also means it is no help for an extra word
  slipped into a sentence.
- **False flags go up next to loud noise.** Real words struck: 0.00% in the control, 0.32% with gaps,
  but nearly all of that is two conditions: **hum** (60 Hz buzz at -6 dB, 1.30%) and **fan** (0.39%).
  The other four gap conditions stay at or below 0.10%. Since nine models transcribe the same audio,
  one spoken word can be struck nine times: the 221 strikes are 74 distinct spoken words. (Before
  `settle()` in `earwitness/check.py` stopped striking one or two swallowed words in running speech,
  this was 0.42%, with hum at 1.70%.) Two
  patterns show in the rows. (1) A short utterance between two long noisy gaps ("Most wonderful",
  "Yes", "Enough") gets parked by the aligner at the gap edge and struck. (2) Under loud hum, the
  voice detector scores real speech near the hum low (median 0.04 on the struck words), and the
  aligner sometimes puts the real words inside the hum gap. An untested guess: the listener normalizes
  each 30 s chunk as a whole, so a chunk that is mostly loud hum makes the speech in it look faint.
- **Moonshine has a different failure: it drops speech.** It invents almost nothing, but loses 21%
  (tiny) and 10% (base) of the spoken words when the gaps are noisy, against 1% in the control.
  Earwitness doesn't detect missing words.
- **All-caps output needs lowercasing first.** The Zipformer writes in capitals, and Earwitness and
  the scorer both read "THE" as an acronym (T-H-E). Before lowercasing, the scorer counted most of its
  correct words as misheard, and Earwitness struck real words like "HANDS" and "OF".
  This script lowercases all-caps transcripts, and the app now does the same before aligning.
- Caveats: the speech is clean read audiobook audio and the noise is synthetic, sitting only in
  the gaps. Word placement comes from Earwitness's own aligner, checked against gap positions we
  know. Slow models ran fewer items (Vosk lgraph only 2, at about 1x real time on a shared CPU). The
  conditions were picked in a pilot because they made some model hallucinate, so hallucination
  rates here are not field rates.
"""


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "transcribe":
        run_transcribe(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "full")
    elif cmd == "check":
        run_check(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "pilot":
        pilot()
    else:
        report()
        print("wrote", OUT / "REPORT.md")
