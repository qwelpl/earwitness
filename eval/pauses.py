"""How often does Whisper invent text when real speech has gaps in it, and how
much of that does Earwitness catch?

python eval/pauses.py ~/Downloads/LibriSpeech/dev-clean-2 [n_items]

Each item is three consecutive LibriSpeech utterances from one chapter (real
readers, human transcripts). The "gaps" version puts 4 to 12 s of non-speech
between them and after the last one; the "control" version butts them together
with 0.3 s of silence. Gap fillers are synthetic: silence, quiet room noise,
pink, brown, mains hum and a simple music bed.

Writes eval/pauses/runs.jsonl (resumable) and eval/pauses/REPORT.md. Clips where
Whisper invented three or more words are saved to eval/pauses/clips/ for demos.
"""
import json
import random
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from earwitness.audio import SR, load  # noqa: E402
from earwitness.check import check, whisper_transcribe  # noqa: E402
from librispeech import utterances  # noqa: E402
from score import label, norm, tally  # noqa: E402
from earwitness.text import tokenize  # noqa: E402
import difflib  # noqa: E402

OUT = ROOT / "eval" / "pauses"
MODELS = ["tiny.en", "base.en", "small.en"]
FILLERS = ["silence", "room", "pink", "brown", "hum", "music"]


def colored(n, rng, power):
    """Noise with a 1/f^power spectrum, scaled to unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(spec / f ** (power / 2), n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def filler(kind, secs, rng):
    n = int(secs * SR)
    t = np.arange(n) / SR
    if kind == "silence":
        return np.zeros(n)
    if kind == "room":
        return 0.003 * colored(n, rng, 1)
    if kind == "pink":
        return 0.02 * colored(n, rng, 1)
    if kind == "brown":
        return 0.03 * colored(n, rng, 2)
    if kind == "hum":
        return 0.03 * (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 120 * t))
    # music: a slow chord progression with a soft plucked melody on top
    chords = [(220, 277, 330), (196, 247, 294), (175, 220, 262), (196, 247, 294)]
    out = np.zeros(n)
    beat = int(0.5 * SR)
    for i in range(0, n, beat * 4):
        seg = slice(i, min(n, i + beat * 4))
        for hz in chords[(i // (beat * 4)) % 4]:
            out[seg] += 0.012 * np.sin(2 * np.pi * hz * t[seg])
    notes = [440, 494, 523, 587, 659]
    for i in range(0, n, beat):
        m = min(n - i, beat)
        env = np.exp(-np.arange(m) / (0.15 * SR))
        out[i:i + m] += 0.02 * env * np.sin(2 * np.pi * rng.choice(notes) * t[i:i + m])
    return out


def strict_label(transcript, truth):
    """score.label, but a garbled word that comes out as a few words ("disdainfully"
    -> "to stay in place") is a mishearing, not an invention. Only pure additions,
    repeats, or replacements that add 10+ letters' worth of extra sound count."""
    hyp, tags = label(transcript, truth)
    a = [norm(w) for w in tokenize(truth)]
    b = [norm(w) for w in hyp]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        extra = len("".join(b[j1:j2]).replace(" ", "")) - len("".join(a[i1:i2]).replace(" ", ""))
        if op == "replace" and extra < 10:
            for j in range(j1, j2):
                if tags[j] == "inserted":
                    tags[j] = "substituted"
    return tags


def items(root, n, rng):
    by_chapter = defaultdict(list)
    for uid, path, text in utterances(root):
        by_chapter[path.parent].append((uid, path, text))
    groups = []
    for utts in by_chapter.values():
        for i in range(0, len(utts) - 2, 3):
            groups.append(utts[i:i + 3])
    rng.shuffle(groups)
    return groups[:n]


def save(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def build(group, kind, seed):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    speech = [load(str(p)) for _, p, _ in group]
    text = " ".join(t for _, _, t in group).lower()
    gaps_audio = []
    for s in speech:
        gaps_audio += [s, filler(kind, rng.uniform(4, 12), noise)]
    control = []
    for s in speech:
        control += [s, np.zeros(int(0.3 * SR))]
    return np.concatenate(gaps_audio).astype(np.float32), np.concatenate(control).astype(np.float32), text


def run(root, n):
    OUT.mkdir(exist_ok=True)
    (OUT / "clips").mkdir(exist_ok=True)
    runs = OUT / "runs.jsonl"
    done = set()
    if runs.exists():
        done = {(r["item"], r["version"], r["model"]) for r in map(json.loads, runs.read_text().splitlines())}
    rng = random.Random(5)
    groups = items(root, n, rng)
    with runs.open("a") as f:
        for k, group in enumerate(groups):
            kind = FILLERS[k % len(FILLERS)]
            item = f"{k:03d}_{kind}"
            gapped, control, truth = build(group, kind, k)
            for version, x in (("gaps", gapped), ("control", control)):
                for m in MODELS:
                    if (item, version, m) in done:
                        continue
                    said = whisper_transcribe(x, m)
                    r = check(x, said or "(nothing)")
                    tags = strict_label(said, truth)
                    flags = [w["verdict"] == "unheard" for w in r["words"]]
                    invented = [w["word"] for w, t in zip(r["words"], tags) if t == "inserted" or t.startswith("dup:")]
                    row = {
                        "item": item, "filler": kind, "version": version, "model": m,
                        "files": [str(p.relative_to(root)) for _, p, _ in group],
                        "seconds": round(len(x) / SR, 1),
                        "truth": truth, "whisper": said,
                        "tags": tags, "flags": flags,
                        "struck": [w["word"] for w in r["words"] if w["verdict"] == "unheard"],
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    if version == "gaps" and len(invented) >= 3:
                        save(OUT / "clips" / f"{item}.wav", x)
            print(f"{k + 1}/{len(groups)} {item}", flush=True)


def rescore(root, shard, of):
    """Re-check every stored Whisper transcript against the same audio with the
    current Earwitness, without calling Whisper again. Writes rescored.<shard>.jsonl;
    `--merge` folds them back into runs.jsonl."""
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    rng = random.Random(5)
    groups = items(root, 120, rng)
    out = OUT / f"rescored.{shard}.jsonl"
    done = set()
    if out.exists():
        done = {(r["item"], r["version"], r["model"]) for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as f:
        for k, group in enumerate(groups):
            if k % of != shard:
                continue
            kind = FILLERS[k % len(FILLERS)]
            item = f"{k:03d}_{kind}"
            gapped, control, _ = build(group, kind, k)
            for row in rows:
                if row["item"] != item or (item, row["version"], row["model"]) in done:
                    continue
                x = gapped if row["version"] == "gaps" else control
                r = check(x, row["whisper"] or "(nothing)")
                row["flags"] = [w["verdict"] == "unheard" for w in r["words"]]
                row["struck"] = [w["word"] for w in r["words"] if w["verdict"] == "unheard"]
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"{k + 1}/{len(groups)} {item}", flush=True)


def merge():
    new = {}
    for p in sorted(OUT.glob("rescored.*.jsonl")):
        for r in map(json.loads, p.read_text().splitlines()):
            new[(r["item"], r["version"], r["model"])] = r
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    missing = [k for k in ((r["item"], r["version"], r["model"]) for r in rows) if k not in new]
    assert not missing, f"{len(missing)} rows not rescored yet"
    (OUT / "runs.jsonl").write_text("".join(json.dumps(new[(r["item"], r["version"], r["model"])]) + "\n" for r in rows))
    for p in OUT.glob("rescored.*.jsonl"):
        p.unlink()


def invented_words(tags):
    """Inserted words, counting a repeated pair as one copy's worth."""
    n = sum(t == "inserted" for t in tags)
    dups = defaultdict(int)
    for t in tags:
        if t.startswith("dup:"):
            dups[t] += 1
    return n + sum(v // 2 for v in dups.values())


def report():
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    for r in rows:
        r["tags"] = strict_label(r["whisper"], r["truth"])
    md = ["# Whisper hallucination on real speech with gaps", "",
          "Generated by `eval/pauses.py`. Each item is three consecutive LibriSpeech dev-clean-2 "
          "utterances (real readers, human transcripts). **gaps**: 4 to 12 s of non-speech between "
          "them and after the last; **control**: the same speech with 0.3 s between. Gap fillers "
          "are synthetic. A transcript **hallucinates** when it contains a run of 3 or more words "
          "that line up with nothing in the human transcript (repeats of a real sentence count).", ""]

    def stats(rs):
        hal = [r for r in rs if invented_words(r["tags"]) >= 3]
        words = sum(invented_words(r["tags"]) for r in rs)
        hours = sum(r["seconds"] for r in rs) / 3600
        return len(rs), len(hal), words, hours

    md += ["## How often Whisper invents text", "",
           "| model | version | transcripts | hallucinating | invented words | per hour of audio |",
           "|---|---|---:|---:|---:|---:|"]
    for m in MODELS:
        for v in ("control", "gaps"):
            n, h, w, hrs = stats([r for r in rows if r["model"] == m and r["version"] == v])
            if n:
                md.append(f"| {m} | {v} | {n} | {h} ({h / n:.0%}) | {w} | {w / hrs:.0f} |")
    md += ["", "## By gap filler (gaps version, all models)", "",
           "| filler | transcripts | hallucinating |", "|---|---:|---:|"]
    for kind in FILLERS:
        n, h, _, _ = stats([r for r in rows if r["version"] == "gaps" and r["filler"] == kind])
        if n:
            md.append(f"| {kind} | {n} | {h} ({h / n:.0%}) |")

    md += ["", "## How much Earwitness catches", "",
           "Word level, all transcripts. Words Whisper misheard (substitutions) are left out.", "",
           "| model | version | invented words caught | precision | real words wrongly struck |",
           "|---|---|---:|---:|---:|"]
    for m in MODELS:
        for v in ("control", "gaps"):
            rs = [r for r in rows if r["model"] == m and r["version"] == v]
            if not rs:
                continue
            t = tally([(tag, fl) for r in rs for tag, fl in zip(r["tags"], r["flags"])])
            md.append(f"| {m} | {v} | {t['tp']}/{t['tp'] + t['fn']} ({t['recall']:.0%}) | "
                      f"{t['precision']:.2f} | {t['fp']} ({t['false_flag_rate']:.1%}) |")

    hal = [r for r in rows if r["version"] == "gaps" and invented_words(r["tags"]) >= 3]
    if hal:
        md += ["", "## Every hallucinating transcript", "",
               "| clip | model | Whisper invented | Earwitness struck |", "|---|---|---|---|"]
        for r in hal:
            ws = r["whisper"].split()
            inv = " ".join(w for w, t in zip(ws, r["tags"]) if t == "inserted" or t.startswith("dup:"))
            md.append(f"| `{r['item']}` | {r['model']} | {inv} | {' '.join(r['struck']) or '-'} |")
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rescore"]:
        rescore(Path(sys.argv[2]).expanduser(), int(sys.argv[3]), int(sys.argv[4]))
        sys.exit()
    if sys.argv[1:2] == ["--merge"]:
        merge()
    elif sys.argv[1:2] != ["--report"]:
        run(Path(sys.argv[1]).expanduser(), int(sys.argv[2]) if len(sys.argv) > 2 else 120)
    report()
    print("wrote", OUT / "REPORT.md")
