"""Compare Whisper and Earwitness's own listener against LibriSpeech's human transcripts.

python eval/librispeech.py ~/Downloads/LibriSpeech/dev-clean-2 [tiny.en base.en]

Writes eval/librispeech/runs.jsonl (one line per clip and model, resumable)
and eval/librispeech/CASES.md.
"""
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from earwitness.audio import load  # noqa: E402
from earwitness.check import check, whisper_transcribe  # noqa: E402
from earwitness.text import spoken  # noqa: E402

OUT = ROOT / "eval" / "librispeech"

# Spelling conventions, not mistakes: LibriSpeech writes these out in full.
SAME = {"MR": "MISTER", "MRS": "MISSUS", "DR": "DOCTOR", "ST": "SAINT", "OK": "OKAY"}


def norm(text):
    out = []
    for w in text.lower().split():
        for t in spoken(w):
            t = t.strip("'")
            out.append(SAME.get(t, t))
    return out


def squash(ws):
    # spacing, apostrophes and British -our spellings aren't mistakes
    return re.sub(r"(?<=[A-Z]{3})OUR(S?)\b", r"OR\1", " ".join(ws)).replace(" ", "").replace("'", "")


def utterances(root):
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            yield uid, trans.parent / f"{uid}.flac", text


def compare(truth, whisper, heard, words):
    """Swaps Whisper got wrong and the listener got right, Whisper's inventions,
    and real words Earwitness struck."""
    lis_ok = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, truth, heard, autojunk=False).get_opcodes():
        if tag == "equal":
            lis_ok.update(range(i1, i2))

    # which display word each normalised Whisper token came from
    owner = []
    for k, w in enumerate(words):
        owner += [k] * len(norm(w["word"]))

    def verdicts(j1, j2):
        ks = sorted({owner[j] for j in range(j1, j2) if j < len(owner)})
        return [words[k]["verdict"] for k in ks]

    swaps, inventions, matched, wrong = [], [], set(), 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, truth, whisper, autojunk=False).get_opcodes():
        if tag == "equal":
            matched.update(range(j1, j2))
            continue
        if tag == "replace" and squash(truth[i1:i2]) == squash(whisper[j1:j2]):
            matched.update(range(j1, j2))
            continue  # "to day" vs "today", "colours" vs "colors"
        wrong += max(i2 - i1, j2 - j1)
        # a long tail of extra words is an invention even when difflib pairs
        # it with a real word or two
        if tag == "insert" or (tag == "replace" and (j2 - j1) - (i2 - i1) >= 3):
            inventions.append({
                "text": " ".join(whisper[j1:j2]),
                "verdicts": verdicts(j1, j2),
                "context": " ".join(truth[max(0, i1 - 4):i2 + 4]),
            })
        elif tag == "replace" and all(i in lis_ok for i in range(i1, i2)):
            swaps.append({
                "truth": " ".join(truth[i1:i2]),
                "whisper": " ".join(whisper[j1:j2]),
                "context": " ".join(truth[max(0, i1 - 5):i2 + 5]),
            })

    # a struck word is a false flag only if every token of it matches the reader
    toks = {}
    for j, k in enumerate(owner):
        toks.setdefault(k, []).append(j)
    false_flags = [w["word"] for k, w in enumerate(words)
                   if w["verdict"] == "unheard" and k in toks and all(j in matched for j in toks[k])]
    return swaps, inventions, wrong, false_flags


def score(uid, file, model, text, said, x):
    r = check(x, said or "(nothing)", model)
    truth = norm(text)
    swaps, inventions, wrong, false_flags = compare(truth, norm(said), norm(r["heard_all"]), r["words"])
    return {
        "id": uid, "file": file, "model": model,
        "truth": text, "whisper": said, "heard": r["heard_all"],
        "n_words": len(truth), "wrong": wrong,
        "swaps": swaps, "inventions": inventions, "false_flags": false_flags,
    }


def run(root, models):
    OUT.mkdir(exist_ok=True)
    runs = OUT / "runs.jsonl"
    # Whisper output is the slow part; keep it and rescore everything else
    said = {}
    if runs.exists():
        said = {(r["id"], r["model"]): r["whisper"] for r in map(json.loads, runs.read_text().splitlines())}
    rows = []
    todo = list(utterances(root))
    for n, (uid, path, text) in enumerate(todo):
        x = load(str(path))
        for m in models:
            s = said.get((uid, m))
            if s is None:
                s = whisper_transcribe(x, m)
            rows.append(score(uid, str(path.relative_to(root)), m, text, s, x))
        if n % 50 == 0:
            print(f"{n}/{len(todo)}", flush=True)
    runs.write_text("".join(json.dumps(r) + "\n" for r in rows))


def report(models):
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    md = ["# Where Whisper is wrong and Earwitness is right", "",
          "LibriSpeech dev-clean-2 (1,089 read-speech clips, human transcripts). "
          "Generated by `eval/librispeech.py`.", "",
          "**Swaps** are words Whisper transcribed wrong where Earwitness's own listener "
          "(wav2vec2, no language model) spelled the human transcript exactly. Earwitness "
          "does not flag these; its listener's spelling shows on the word card. "
          "**Inventions** are words Whisper wrote that the reader never said; "
          "\"caught\" means Earwitness struck them as unheard.", ""]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue
        words = sum(r["n_words"] for r in rs)
        swaps = [(r, s) for r in rs for s in r["swaps"]]
        inv = [(r, i) for r in rs for i in r["inventions"]]
        caught = [(r, i) for r, i in inv if "unheard" in i["verdicts"]]
        inv_words = sum(len(i["text"].split()) for _, i in inv)
        ff = sum(len(r["false_flags"]) for r in rs)
        md += [f"## Whisper {m}", "",
               f"- Clips: {len(rs)}, words: {words}, Whisper word errors: {sum(r['wrong'] for r in rs)}",
               f"- Swaps the listener got right: {len(swaps)} in {len({r['id'] for r, _ in swaps})} clips",
               f"- Inventions: {len(inv)} ({inv_words} words); Earwitness struck {len(caught)} of them",
               f"- Real words Earwitness wrongly struck: {ff}", ""]
        if caught:
            md += ["### Inventions Earwitness caught", "", "| file | Whisper added | near |", "|---|---|---|"]
            md += [f"| `{r['file']}` | {i['text'].lower()} | {i['context'].lower()} |" for r, i in caught]
            md.append("")
        missed = [(r, i) for r, i in inv if "unheard" not in i["verdicts"]]
        if missed:
            md += ["### Inventions Earwitness missed", "", "| file | Whisper added | marked |", "|---|---|---|"]
            md += [f"| `{r['file']}` | {i['text'].lower()} | {', '.join(i['verdicts'])} |" for r, i in missed]
            md.append("")
        if swaps:
            md += ["### Swaps", "", "| file | said | Whisper wrote | near |", "|---|---|---|---|"]
            md += [f"| `{r['file']}` | **{s['truth'].lower()}** | {s['whisper'].lower()} | {s['context'].lower()} |"
                   for r, s in swaps]
            md.append("")
        fl = [r for r in rs if r["false_flags"]]
        if fl:
            md += ["### Real words Earwitness struck by mistake", "", "| file | struck |", "|---|---|"]
            md += [f"| `{r['file']}` | {', '.join(r['false_flags'])} |" for r in fl]
            md.append("")
    (OUT / "CASES.md").write_text("\n".join(md))


if __name__ == "__main__":
    root = Path(sys.argv[1]).expanduser()
    models = sys.argv[2:] or ["tiny.en", "base.en"]
    run(root, models)
    report(models)
    print("wrote", OUT / "CASES.md")
