"""Does Earwitness hold up on real conversations, with no gaps added?

python eval/real_calls.py fetch ~/Downloads/primock57-full
python eval/real_calls.py run ~/Downloads/primock57-full [--only day1_consultation01]
python eval/real_calls.py report
python eval/real_calls.py --set fareez fetch|run|report   (see eval/fareez.py)

PriMock57 (Korfiatis et al., ACL 2022, CC BY 4.0): 57 mock GP consultations by
video call, real clinicians and actor patients, each speaker on their own channel
with a hand-made timed transcript. `fetch` clones the official repo
(github.com/babylonhealth/primock57), downloads the two channels of each
consultation from GitHub's LFS store, checks them against the repo's sha256,
adds them into one track and keeps that as FLAC (the audio itself is untouched).

`run` transcribes each whole consultation with Whisper exactly as the app does,
checks the transcript against the audio with Earwitness (which works through
long audio a minute at a time, see earwitness/align.py score_long) and appends
to eval/primock/runs.jsonl, so it can be stopped and resumed. `report` labels
every transcript word against the human transcript and writes REPORT.md and
summary.json.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from earwitness import check as ew  # noqa: E402
from earwitness.audio import SR, load  # noqa: E402

OUT = ROOT / "eval" / "primock"
MODELS = ["tiny.en", "base.en", "small.en"]
# one letter per word verdict in runs.jsonl
CODE = {"heard": "h", "unclear": "c", "unheard": "x", "unscored": "-"}
REPO = "https://github.com/babylonhealth/primock57.git"
MEDIA = "https://media.githubusercontent.com/media/babylonhealth/primock57/main/audio/"


def names(folder):
    return sorted(p.name.replace("_doctor.TextGrid", "")
                  for p in (folder / "repo" / "transcripts").glob("*_doctor.TextGrid"))


def lfs_pointer(path):
    text = path.read_text()
    return re.search(r"sha256:(\w+)", text).group(1), int(re.search(r"size (\d+)", text).group(1))


def download(url, sha, size, dst):
    h = hashlib.sha256()
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != sha or dst.stat().st_size != size:
        dst.unlink()
        raise RuntimeError(f"{url} does not match the repo's LFS pointer")


def fetch(folder):
    import soundfile as sf
    repo = folder / "repo"
    if not repo.exists():
        subprocess.run(["git", "-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=",
                        "-c", "filter.lfs.required=false", "clone", "--depth", "1", REPO, str(repo)],
                       check=True, env={"GIT_LFS_SKIP_SMUDGE": "1", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"})
    mixed = folder / "mixed"
    mixed.mkdir(exist_ok=True)
    for name in names(folder):
        dst = mixed / f"{name}.flac"
        if dst.exists():
            continue
        tracks = []
        for who in ("doctor", "patient"):
            sha, size = lfs_pointer(repo / "audio" / f"{name}_{who}.wav")
            tmp = mixed / f"{name}_{who}.wav"
            download(MEDIA + f"{name}_{who}.wav", sha, size, tmp)
            tracks.append(load(str(tmp)))
            tmp.unlink()
        n = min(map(len, tracks))
        x = tracks[0][:n] + tracks[1][:n]
        clipped = int(np.sum(np.abs(x) > 1))
        sf.write(str(dst), np.clip(x, -1, 1), SR, subtype="PCM_16")
        print(f"{name} {n / SR / 60:.1f} min, {clipped} clipped samples", flush=True)


def utterances(path):
    """(start, end, text) for every non-empty interval, tags still in."""
    text = Path(path).read_text()
    out = []
    for a, b, t in re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"', text):
        if t.strip():
            out.append((float(a), float(b), t.strip()))
    return out


def reference(folder, name):
    turns = []
    for who in ("doctor", "patient"):
        for a, b, t in utterances(folder / "repo" / "transcripts" / f"{name}_{who}.TextGrid"):
            turns.append({"start": a, "end": b, "who": who, "raw": t,
                          "text": re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", t)).strip()})
    turns.sort(key=lambda u: (u["start"], u["end"]))
    return turns


class Primock:
    out = OUT
    default = "~/Downloads/primock57-full"
    names = staticmethod(names)
    fetch = staticmethod(fetch)
    reference = staticmethod(reference)

    @staticmethod
    def audio(folder, name):
        return folder / "mixed" / f"{name}.flac"


class Memo:
    """Keeps the last result per input, so the three transcripts of one consultation
    share one pass of the acoustic model and the voice detector."""

    def __init__(self, fn):
        self.fn, self.key, self.val = fn, None, None

    def __call__(self, x, *a, **k):
        key = (len(x), float(x[::997].sum()))
        if key != self.key:
            self.key, self.val = key, self.fn(x, *a, **k)
        return self.val


def transcribe(x, model):
    # the same call as earwitness.check.whisper_transcribe, keeping segment times
    ew.whisper_transcribe(x[:SR], model)
    segs, _ = ew._whisper[model].transcribe(x, vad_filter=False)
    segs = [(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in segs]
    return " ".join(t for _, _, t in segs), segs


def run(data, folder, only, models):
    data.out.mkdir(parents=True, exist_ok=True)
    runs = data.out / "runs.jsonl"
    done = set()
    if runs.exists():
        done = {(r["name"], r["model"]) for r in map(json.loads, runs.read_text().splitlines())}
    ac, vd = ew.acoustic(), ew.vad()
    ac.log_probs = Memo(ac.log_probs)
    vd.probs = Memo(vd.probs)
    with runs.open("a") as f:
        for name in data.names(folder):
            if only and name not in only:
                continue
            todo = [m for m in models if (name, m) not in done]
            if not todo:
                continue
            path = data.audio(folder, name)
            if not path.exists():
                continue
            x = load(str(path))
            for m in todo:
                t = time.time()
                said, segs = transcribe(x, m)
                t_whisper = time.time() - t
                t = time.time()
                r = ew.check(x, said or "(nothing)")
                t_check = time.time() - t
                row = {
                    "name": name, "model": m, "seconds": round(len(x) / SR, 1),
                    "whisper": said, "segments": segs,
                    "verdicts": "".join(CODE[w["verdict"]] for w in r["words"]),
                    "starts": [w["start"] for w in r["words"]],
                    "ends": [w["end"] for w in r["words"]],
                    "support": [w["support"] for w in r["words"]],
                    "speech": [None if w["speech"] is None else round(w["speech"], 2) for w in r["words"]],
                    "claims": [{k: c[k] for k in ("text", "start", "end", "heard")} for c in r["claims"]],
                    "timings": {"whisper": round(t_whisper, 1), "check": round(t_check, 1), **r["timings"]},
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{name} {m}: {len(said.split())} words, {len(r['claims'])} claims, "
                      f"whisper {t_whisper:.0f}s check {t_check:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "run", "report"])
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--set", choices=["primock", "fareez"], default="primock")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--models", nargs="*", default=MODELS)
    args = ap.parse_args()
    if args.set == "fareez":
        from fareez import Fareez as data
    else:
        data = Primock
    folder = (args.folder or Path(data.default)).expanduser()
    if args.cmd == "fetch":
        data.fetch(folder)
    elif args.cmd == "run":
        run(data, folder, args.only, args.models)
    else:
        from real_report import report
        report(data, folder)


if __name__ == "__main__":
    main()
