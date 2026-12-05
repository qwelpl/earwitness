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

# Never used for tuning. Different voices, accents and scripts.
HELDOUT = {
    "intake": [
        "My mother takes metformin in the morning.",
        "She stopped the blood thinner two weeks ago.",
        "Her last fall was in October.",
    ],
    "witness": [
        "The car was blue, I think.",
        "It turned left onto Pine Street.",
        "I didn't get the plate number.",
    ],
    "interview": [
        "Um, I worked there for about three years.",
        "Then the, the warehouse closed.",
        "I'm looking for something part time.",
    ],
    "lecture": [
        "Today we'll look at enzyme kinetics.",
        "The rate depends on substrate concentration.",
        "We'll do an example after the break.",
    ],
}
VOICES = ["Daniel", "Karen", "Moira", "Rishi", "Tessa", "Grandpa (English (US))"]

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


def speak(text, path, voice=None):
    aiff = path.with_suffix(".aiff")
    run(["say"] + (["-v", voice] if voice else []) + ["-o", str(aiff), text])
    run(["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(path)])
    aiff.unlink()


def build(name, lines, filler, out_dir, voice=None):
    fname, src, secs = filler
    tmp = out_dir / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, line in enumerate(lines):
        p = tmp / f"line{i}.wav"
        speak(line, p, voice)
        g = tmp / f"gap{i}.wav"
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", src, "-t", str(secs), "-ar", "16000", "-ac", "1", str(g)])
        parts += [p, g]
    listfile = tmp / "list.txt"
    listfile.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    out = out_dir / f"{name}_{fname}.wav"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy", str(out)])
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    return out


def main():
    heldout = "--heldout" in sys.argv
    scripts = HELDOUT if heldout else SCRIPTS
    out_dir = OUT.parent / "heldout" if heldout else OUT
    out_dir.mkdir(exist_ok=True)
    truth_path = out_dir / "truth.json"
    truth = json.loads(truth_path.read_text()) if truth_path.exists() else {}
    k = 0
    for name, lines in scripts.items():
        for f in FILLERS:
            voice = VOICES[k % len(VOICES)] if heldout else None
            k += 1
            out = build(name, lines, f, out_dir, voice)
            truth[out.name] = " ".join(lines)
            print(out.name, voice or "")
    truth_path.write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()
