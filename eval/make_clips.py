"""Builds test clips with macOS `say` plus ffmpeg noise, and records the true script for each.

Whisper hallucinates mostly when pauses aren't clean silence, so every clip
puts some kind of non-speech into the gaps.
"""
import json
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).parent / "clips"

SCRIPTS = {
    "clinic": [
        "Patient reports mild chest pain since Tuesday.",
        "She denies shortness of breath and has no history of heart disease.",
        "Plan is an ECG and follow up next week.",
    ],
    "deposition": [
        "I left the office around six that evening.",
        "I did not see anyone in the parking lot.",
        "I called my sister when I got home.",
    ],
    "aphasia": [
        "I want to go to the store.",
        "The, the coffee was hot.",
        "My son drives me on Fridays.",
    ],
    "voicemail": [
        "Hi, it's Dana from the pharmacy.",
        "Your prescription is ready for pickup.",
        "We close at eight tonight.",
    ],
}

# name, lavfi source for the gap, gap seconds
FILLERS = [
    ("silence", "anullsrc=r=16000:cl=mono", 8),
    ("pink", "anoisesrc=color=pink:amplitude=0.03:sample_rate=16000", 8),
    ("brown", "anoisesrc=color=brown:amplitude=0.06:sample_rate=16000", 10),
    ("hum", "sine=frequency=120:sample_rate=16000,volume=0.05", 8),
    ("music", "sine=frequency=440:sample_rate=16000,tremolo=f=3:d=0.9,volume=0.08", 10),
]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def speak(text, path):
    aiff = path.with_suffix(".aiff")
    run(["say", "-o", str(aiff), text])
    run(["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(path)])
    aiff.unlink()


def build(name, lines, filler):
    fname, src, secs = filler
    tmp = OUT / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, line in enumerate(lines):
        p = tmp / f"line{i}.wav"
        speak(line, p)
        g = tmp / f"gap{i}.wav"
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", src, "-t", str(secs), "-ar", "16000", "-ac", "1", str(g)])
        parts += [p, g]
    listfile = tmp / "list.txt"
    listfile.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    out = OUT / f"{name}_{fname}.wav"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy", str(out)])
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    return out


def main():
    OUT.mkdir(exist_ok=True)
    only = sys.argv[1:]
    truth_path = OUT / "truth.json"
    truth = json.loads(truth_path.read_text()) if truth_path.exists() else {}
    for name, lines in SCRIPTS.items():
        if only and name not in only:
            continue
        for f in FILLERS:
            out = build(name, lines, f)
            truth[out.name] = " ".join(lines)
            print(out.name)
    truth_path.write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()
