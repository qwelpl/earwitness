"""Transcribes every clip with a few Whisper sizes and saves the raw output.

Usage: python eval/whisper_runs.py [model ...]
"""
import json
import os
import sys
from pathlib import Path

from faster_whisper import WhisperModel

CLIPS = Path(os.environ.get("EW_CLIPS", Path(__file__).parent / "clips"))
models = sys.argv[1:] or ["base.en", "small.en"]

outpath = CLIPS / "whisper.json"
results = json.loads(outpath.read_text()) if outpath.exists() else {}

for name in models:
    m = WhisperModel(name, device="cpu", compute_type="int8")
    for wav in sorted(CLIPS.glob("*.wav")):
        segs, _ = m.transcribe(str(wav), vad_filter=False)
        segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]
        results.setdefault(wav.name, {})[name] = segs
        print(f"{wav.name:24} {name:9} " + " / ".join(f"[{s['start']:.0f}-{s['end']:.0f}] {s['text']}" for s in segs))

outpath.write_text(json.dumps(results, indent=1))
