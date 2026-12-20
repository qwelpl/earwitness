"""Harder gaps, more speech-to-text models, none of them Whisper.

The pauses benchmark (eval/pauses.py) barely got non-Whisper models to invent
anything: Moonshine never did and Vosk small did 4 times out of 120. This one
makes the gaps longer (15 to 40 s), louder relative to the speech, and of more
kinds (fans, rain, typing, traffic, beeps, breathing, music with drums), and
runs eight models:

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

Writes eval/hard_gaps/said/*.jsonl, runs.jsonl, REPORT.md and summary.json.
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
from score import tally  # noqa: E402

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
FEWER = {"vosk-lgraph": 24, "canary-180m": 16, "parakeet-tdt": 24, "zipformer-stream": 24, "canary-180m-vad": 24}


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
    done = {(r["k"], r["cond"], r["model"]) for r in read(path)}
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
    rows.sort(key=lambda r: (r["k"], r["cond"], MODELS.index(r["model"])))
    (OUT / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        r["tags"] = strict_label(r["said"], r["truth"])
    return rows


def stats(rs):
    hal = [r for r in rs if invented_words(r["tags"]) >= 3]
    t = tally([(tag, fl) for r in rs for tag, fl in zip(r["tags"], r["flags"])])
    words = sum(len(r["truth"].split()) for r in rs)
    return {
        "transcripts": len(rs),
        "hallucinating": len(hal),
        "hallucinating_flagged": sum(any(f and (t == "inserted" or t.startswith("dup:"))
                                         for t, f in zip(r["tags"], r["flags"])) for r in hal),
        "invented_words": t["tp"] + t["fn"],
        "caught": t["tp"],
        "real_words": t["fp"] + t["tn"],
        "real_struck": t["fp"],
        "spoken_words": words,
        "dropped": sum(dropped(r) for r in rs),
    }


def fmt(s):
    if not s["transcripts"]:
        return " | ".join(["0"] + ["-"] * 5)
    inv, real = s["invented_words"], s["real_words"]
    caught = f"{s['caught']}/{inv} ({s['caught'] / inv:.0%})" if inv else "-"
    hal = s["hallucinating"]
    flagged = f"{s['hallucinating_flagged']}/{hal}" if hal else "-"
    return (f"{s['transcripts']} | {s['dropped'] / s['spoken_words']:.1%} | {hal} ({hal / s['transcripts']:.0%}) | "
            f"{flagged} | {caught} | {s['real_struck']} of {real} ({s['real_struck'] / max(1, real):.2%})")


def report():
    rows = load_rows()
    conds = full_conditions()
    gap = [r for r in rows if r["cond"] != "control"]
    ctl = [r for r in rows if r["cond"] == "control"]
    n_items = len({r["k"] for r in rows})
    head = ("| transcripts | spoken words dropped | hallucinating (3+ invented) | of those, flagged | "
            "invented words caught | real words wrongly struck |")
    rule = "|---:|---:|---:|---:|---:|---:|"
    md = ["# Earwitness on hallucinations from speech-to-text models that are not Whisper", "",
          f"Generated by `eval/hard_gaps.py`. {n_items} items, each three consecutive LibriSpeech "
          "dev-clean-2 utterances (the same items, in the same order, as `eval/pauses.py`). "
          "**gaps**: 15 to 40 s of synthetic non-speech after each utterance, at the loudness shown "
          "relative to the speech; **control**: the same speech with 0.3 s of silence between. "
          "Scored with `pauses.strict_label` and `score.tally`, like every other benchmark here. "
          "A transcript **hallucinates** when it holds 3 or more invented words. Offline models get "
          "the audio in windows of at most 20 s cut at the quietest point (as in `other_models.py`), "
          "so the gaps reach them; Vosk and the streaming Zipformer get the whole stream.", "",
          "Models: " + ", ".join(MODELS) + ". Conditions: " +
          ", ".join(f"{c} ({CONDITIONS[c][0]}, {CONDITIONS[c][1]} dB)" for c in conds) + ".", "",
          "## All models together", "", "| version " + head, "|---" + rule,
          f"| gaps | {fmt(stats(gap))} |", f"| control | {fmt(stats(ctl))} |", "",
          "## Side by side, per model", "", "| model | version " + head, "|---|---" + rule]
    summary = {"items": n_items, "gaps": stats(gap), "control": stats(ctl), "models": {}, "conditions": {}}
    for m in MODELS:
        for v, rs in (("gaps", gap), ("control", ctl)):
            sub = [r for r in rs if r["model"] == m]
            if sub:
                s = stats(sub)
                summary["models"].setdefault(m, {})[v] = s
                md.append(f"| {m} | {v} | {fmt(s)} |")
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
        s = stats(rs)
        summary["conditions"][c] = s
        caught = f"{s['caught']}/{s['invented_words']}" if s["invented_words"] else "-"
        md.append(f"| {c} | " + " | ".join(cells) + f" | {s['hallucinating']}/{s['transcripts']} | {caught} | "
                  f"{s['real_struck']} of {s['real_words']} ({s['real_struck'] / max(1, s['real_words']):.2%}) |")

    hal = [r for r in rows if invented_words(r["tags"]) >= 3]
    md += ["", f"## Every hallucinating transcript ({len(hal)})", "",
           "Invented words Earwitness did not strike are in **bold**.", "",
           "| clip | model | invented | Earwitness struck | missed |", "|---|---|---|---|---|"]
    misses = []
    for r in sorted(hal, key=lambda r: (r["model"], r["k"], r["cond"])):
        ws = tokenize(r["said"])
        miss = [(w, sp) for w, t, fl, sp in zip(ws, r["tags"], r["flags"], r["speech"])
                if (t == "inserted" or t.startswith("dup:")) and not fl]
        misses += [(r, w, sp) for w, sp in miss]
        inv = " ".join(f"**{w}**" if (t == "inserted" or t.startswith("dup:")) and not fl else w
                       for w, t, fl in zip(ws, r["tags"], r["flags"]) if t == "inserted" or t.startswith("dup:"))
        md.append(f"| `{r['item']}` | {r['model']} | {inv} | {' '.join(r['struck']) or '-'} | {len(miss)} |")

    small = [r for r in rows if 0 < invented_words(r["tags"]) < 3]
    s_small = tally([(t, fl) for r in small for t, fl in zip(r["tags"], r["flags"])])
    md += ["", "## Smaller insertions (1 or 2 invented words)", "",
           f"{len(small)} transcripts, {s_small['tp'] + s_small['fn']} invented words, "
           f"{s_small['tp']} struck. These are mostly a stray filler word (\"the\", \"and\", \"huh\") "
           "at an utterance edge or on noise, so they are listed in runs.jsonl, not here."]

    md += ["", "## Invented words Earwitness missed", ""]
    if misses:
        sp = [s for _, _, s in misses if s is not None]
        md += [f"{len(misses)} words. Mean voice-detector score under them: {np.mean(sp):.2f} "
               "(0 = no voice, 1 = voice). Verdicts given: " +
               ", ".join(f"{v} {n}" for v, n in sorted(count_verdicts(misses).items())) + ".", "",
               "| clip | model | word | verdict | voice score |", "|---|---|---|---|---:|"]
        for r, w, s in misses[:80]:
            i = next(i for i, (ww, t, fl) in enumerate(zip(tokenize(r["said"]), r["tags"], r["flags"]))
                     if ww == w and (t == "inserted" or t.startswith("dup:")) and not fl)
            md.append(f"| `{r['item']}` | {r['model']} | {w} | {r['verdicts'][i]} | "
                      f"{'-' if s is None else f'{s:.2f}'} |")
    else:
        md.append("None.")

    fp = [(r, w, v) for r in rows for w, t, fl, v in zip(tokenize(r["said"]), r["tags"], r["flags"], r["verdicts"])
          if fl and t == "ok"]
    md += ["", f"## Every real word Earwitness struck ({len(fp)})", ""]
    if fp:
        md += ["| clip | model | word |", "|---|---|---|"]
        md += [f"| `{r['item']}` | {r['model']} | {w} |" for r, w, _ in fp]
    else:
        md.append("None.")

    md += ["", "## Speed (Mac CPU, 2 threads per model)", "", "| model | transcribe time / audio time |", "|---|---:|"]
    for m in MODELS:
        sub = [r for r in rows if r["model"] == m]
        if sub:
            md.append(f"| {m} | {sum(r['asr_s'] for r in sub) / sum(r['seconds'] for r in sub):.3f} |")
    hours = sum(r["seconds"] for r in rows) / 3600
    md.append(f"\n{len(rows)} transcripts, {hours:.1f} h of audio. Earwitness check: "
              f"{np.mean([r['check_s'] for r in rows]):.1f} s per transcript (listener and VAD shared across models).")
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")
    summary["hallucinating_transcripts"] = [
        {"item": r["item"], "model": r["model"], "invented": inv_text(r), "struck": r["struck"]} for r in hal]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def count_verdicts(misses):
    out = defaultdict(int)
    for r, w, _ in misses:
        i = next(i for i, (ww, t, fl) in enumerate(zip(tokenize(r["said"]), r["tags"], r["flags"]))
                 if ww == w and (t == "inserted" or t.startswith("dup:")) and not fl)
        out[r["verdicts"][i]] += 1
    return out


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
