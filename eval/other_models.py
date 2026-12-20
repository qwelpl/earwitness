"""The pauses benchmark (eval/pauses.py) run on speech-to-text models that are
not Whisper: Moonshine tiny and base (ONNX) and Vosk (small English Kaldi model).

python eval/other_models.py ~/Downloads/LibriSpeech/dev-clean-2 [n_items]
python eval/other_models.py --report

Same items, gap fillers and seeds as pauses.py; its functions are reused as is.
Moonshine only takes short clips, so long audio is cut into windows of at most
20 s, each cut placed at the quietest 50 ms between 12 and 20 s into the window.
Gaps go to the model like they go to Whisper; words are rarely split.

Writes eval/other_models/runs.jsonl (resumable) and eval/other_models/REPORT.md.
Whisper rows are read back from eval/pauses/runs.jsonl and scored the same way.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from earwitness.audio import SR  # noqa: E402
from earwitness.check import check  # noqa: E402
from earwitness.text import tokenize  # noqa: E402
from pauses import FILLERS, build, invented_words, items, strict_label  # noqa: E402
from score import tally  # noqa: E402

import random  # noqa: E402

OUT = ROOT / "eval" / "other_models"
MODELS = ["moonshine-tiny", "moonshine-base", "vosk-small"]
WHISPER = ["tiny.en", "base.en", "small.en"]
VOSK_MODEL = "vosk-model-small-en-us-0.15"

_loaded = {}


def windows(x, longest=20.0, earliest=12.0):
    hop = int(0.05 * SR)
    out, start = [], 0
    while len(x) - start > longest * SR:
        lo, hi = start + int(earliest * SR), start + int(longest * SR)
        frames = x[lo:hi][: (hi - lo) // hop * hop].reshape(-1, hop)
        cut = lo + int(np.argmin((frames ** 2).mean(1))) * hop + hop // 2
        out.append(x[start:cut])
        start = cut
    out.append(x[start:])
    return [w for w in out if len(w) > 0.1 * SR]


def moonshine(x, size):
    from moonshine_onnx import MoonshineOnnxModel, load_tokenizer
    if size not in _loaded:
        _loaded[size] = (MoonshineOnnxModel(model_name=size), load_tokenizer())
    model, tok = _loaded[size]
    parts = []
    for w in windows(x):
        tokens = model.generate(w[None].astype(np.float32))
        parts.append(tok.decode_batch(tokens)[0].strip())
    return " ".join(p for p in parts if p)


def vosk(x):
    from vosk import KaldiRecognizer, Model, SetLogLevel
    if "vosk" not in _loaded:
        SetLogLevel(-1)
        _loaded["vosk"] = Model(model_name=VOSK_MODEL)
    rec = KaldiRecognizer(_loaded["vosk"], SR)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    parts = []
    for i in range(0, len(pcm), 8000):
        if rec.AcceptWaveform(pcm[i:i + 8000]):
            parts.append(json.loads(rec.Result())["text"])
    parts.append(json.loads(rec.FinalResult())["text"])
    return " ".join(p for p in parts if p)


def transcribe(x, m):
    if m.startswith("moonshine"):
        return moonshine(x, m.split("-")[1])
    return vosk(x)


def run(root, n):
    OUT.mkdir(exist_ok=True)
    runs = OUT / "runs.jsonl"
    done = set()
    if runs.exists():
        done = {(r["item"], r["version"], r["model"]) for r in map(json.loads, runs.read_text().splitlines())}
    groups = items(root, n, random.Random(5))
    for m in MODELS:
        transcribe(np.zeros(SR, dtype=np.float32), m)
    with runs.open("a") as f:
        for k, group in enumerate(groups):
            kind = FILLERS[k % len(FILLERS)]
            item = f"{k:03d}_{kind}"
            gapped, control, truth = build(group, kind, k)
            for version, x in (("gaps", gapped), ("control", control)):
                for m in MODELS:
                    if (item, version, m) in done:
                        continue
                    t0 = time.time()
                    said = transcribe(x, m)
                    t1 = time.time()
                    r = check(x, said or "(nothing)")
                    row = {
                        "item": item, "filler": kind, "version": version, "model": m,
                        "files": [str(p.relative_to(root)) for _, p, _ in group],
                        "seconds": round(len(x) / SR, 1),
                        "truth": truth, "said": said,
                        "flags": [w["verdict"] == "unheard" for w in r["words"]],
                        "struck": [w["word"] for w in r["words"] if w["verdict"] == "unheard"],
                        "asr_s": round(t1 - t0, 2), "check_s": round(time.time() - t1, 2),
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
            print(f"{k + 1}/{len(groups)} {item}", flush=True)


def load_rows():
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    whisper = [json.loads(l) for l in (ROOT / "eval" / "pauses" / "runs.jsonl").read_text().splitlines()]
    ours = {r["item"] for r in rows}
    for r in whisper:
        r["said"] = r.pop("whisper")
        r["model"] = "whisper " + r["model"]
    # only items this run covered, so every model sees the same audio
    rows += [r for r in whisper if r["item"] in ours]
    for r in rows:
        r["tags"] = strict_label(r["said"], r["truth"])
        if len(r["tags"]) != len(r["flags"]):
            print("token mismatch", r["item"], r["model"], len(r["tags"]), len(r["flags"]))
    return rows


def inv_text(r):
    return " ".join(w for w, t in zip(tokenize(r["said"]), r["tags"]) if t == "inserted" or t.startswith("dup:"))


def report():
    rows = load_rows()
    models = ["whisper " + m for m in WHISPER] + MODELS
    n_items = len({r["item"] for r in rows if r["model"] in MODELS})
    md = ["# Earwitness on speech-to-text models that are not Whisper", "",
          f"Generated by `eval/other_models.py`. The same {n_items} items as `eval/pauses.py` "
          "(three consecutive LibriSpeech dev-clean-2 utterances; **gaps**: 4 to 12 s of synthetic "
          "non-speech between and after them; **control**: 0.3 s between), the same fillers and seeds, "
          "scored with the same `strict_label` and `score.tally`. Whisper rows are recomputed from "
          "`eval/pauses/runs.jsonl` for the same items.", "",
          "- **Moonshine** tiny and base (`useful-moonshine-onnx`, float ONNX weights from "
          "UsefulSensors/moonshine, default `generate`, up to 192 tokens per window). Audio cut "
          "into windows of at most 20 s, each cut at the quietest 50 ms between 12 and 20 s into "
          "the window, so gaps reach the model just as they reach Whisper.",
          f"- **Vosk** `{VOSK_MODEL}` (Kaldi, streaming, whole file fed in 0.25 s blocks). "
          "Lowercase, no punctuation.", "",
          "A transcript **hallucinates** when it holds 3 or more invented words (a run of words "
          "that lines up with nothing in the human transcript; repeats count). Words the model "
          "misheard (substitutions) are left out of the word-level scores.", "",
          "## Side by side", "",
          "| model | version | transcripts | WER-ish (subs+ins / words) | hallucinating (3+ invented) | invented words | caught | precision | real words wrongly struck |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        for v in ("gaps", "control"):
            rs = [r for r in rows if r["model"] == m and r["version"] == v]
            if not rs:
                continue
            hal = sum(invented_words(r["tags"]) >= 3 for r in rs)
            inv = sum(invented_words(r["tags"]) for r in rs)
            bad = sum(t != "ok" for r in rs for t in r["tags"])
            words = sum(len(r["truth"].split()) for r in rs)
            t = tally([(tag, fl) for r in rs for tag, fl in zip(r["tags"], r["flags"])])
            caught = f"{t['tp']}/{t['tp'] + t['fn']} ({t['recall']:.0%})" if t["tp"] + t["fn"] else "-"
            prec = f"{t['precision']:.2f}" if t["tp"] + t["fp"] else "-"
            md.append(f"| {m} | {v} | {len(rs)} | {bad / words:.1%} | {hal} ({hal / len(rs):.0%}) | {inv} | "
                      f"{caught} | {prec} | {t['fp']} of {t['fp'] + t['tn']} ({t['false_flag_rate']:.2%}) |")

    md += ["", "## By gap filler (gaps version, hallucinating transcripts)", "",
           "| filler | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models)]
    for kind in FILLERS:
        cells = []
        for m in models:
            rs = [r for r in rows if r["model"] == m and r["version"] == "gaps" and r["filler"] == kind]
            cells.append(f"{sum(invented_words(r['tags']) >= 3 for r in rs)}/{len(rs)}")
        md.append(f"| {kind} | " + " | ".join(cells) + " |")

    hal = [r for r in rows if r["model"] in MODELS and invented_words(r["tags"]) >= 3]
    md += ["", "## Every hallucinating transcript from the new models", ""]
    if hal:
        md += ["| clip | version | model | invented | Earwitness struck |", "|---|---|---|---|---|"]
        for r in sorted(hal, key=lambda r: (r["model"], r["item"])):
            md.append(f"| `{r['item']}` | {r['version']} | {r['model']} | {inv_text(r)} | {' '.join(r['struck']) or '-'} |")
    else:
        md.append("None.")

    fp = [(r, w) for r in rows if r["model"] in MODELS
          for w, t, fl in zip(tokenize(r["said"]), r["tags"], r["flags"]) if fl and t == "ok"]
    md += ["", "## Every real word Earwitness struck on the new models", ""]
    if fp:
        md += ["| clip | version | model | word |", "|---|---|---|---|"]
        for r, w in fp:
            md.append(f"| `{r['item']}` | {r['version']} | {r['model']} | {w} |")
    else:
        md.append("None.")

    secs = {m: sum(r.get("asr_s", 0) for r in rows if r["model"] == m) for m in MODELS}
    audio = sum(r["seconds"] for r in rows if r["model"] == MODELS[0]) or 1
    md += ["", "## Speed (Mac CPU)", "",
           "| model | transcribe time / audio time |", "|---|---:|"]
    for m in MODELS:
        md.append(f"| {m} | {secs[m] / audio:.3f} |")
    chk = sum(r.get("check_s", 0) for r in rows if r["model"] in MODELS)
    n = sum(1 for r in rows if r["model"] in MODELS)
    md.append(f"\nEarwitness check: {chk / max(1, n):.1f} s per transcript on average.")
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--report"]:
        run(Path(sys.argv[1]).expanduser(), int(sys.argv[2]) if len(sys.argv) > 2 else 120)
    report()
    print("wrote", OUT / "REPORT.md")
