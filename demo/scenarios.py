"""Longer, realistic demo recordings, and which of them make Whisper invent text.

python demo/scenarios.py [--variants 4] [--start 0] [--scale 1.0] [--only name ...]

Each scenario is a script of turns spoken by macOS voices, with room tone under
everything and the pauses real conversations have: a doctor examining, a patient
searching for a word, hold music on a call. Every variant is transcribed by
Whisper tiny, base and small and checked by Earwitness. Variants where Whisper
wrote three or more words that nobody said are kept in demo/out/ with a
manifest. Whisper decides what it invents; this script only finds the cases.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from earwitness.audio import SR, load  # noqa: E402
from earwitness.check import check, whisper_transcribe  # noqa: E402
from pauses import filler, invented_words, save, strict_label  # noqa: E402

OUT = ROOT / "demo" / "out"
MODELS = ["tiny.en", "base.en", "small.en"]

DOC = "Samantha (English (US))"
PT = "Grandpa (English (US))"
PT2 = "Daniel (English (UK))"
NURSE = "Karen"
CALLER = "Moira (English (Ireland))"

# (voice, text, pause after in seconds as (lo, hi))
SCENARIOS = {
    "clinic_visit": {
        "title": "Clinic visit",
        "gap": ["silence", "room"],
        "turns": [
            (DOC, "Good morning. What brings you in today?", (1, 2)),
            (PT, "It's my chest. It's been tight for about three days now.", (1, 2)),
            (DOC, "Does the tightness come on when you walk, or when you're resting?", (1, 2)),
            (PT, "Mostly when I climb the stairs. It goes away if I sit down.", (2, 3)),
            (DOC, "Any shortness of breath, sweating, pain going into your arm or jaw?", (1, 2)),
            (PT, "No. No sweating. Maybe a little short of breath.", (1, 2)),
            (DOC, "All right. I'm going to listen to your heart. Take a deep breath for me.", (7, 12)),
            (DOC, "And again.", (6, 10)),
            (DOC, "Your heart sounds regular. Your lungs are clear.", (2, 3)),
            (DOC, "Are you taking anything at the moment?", (2, 3)),
            (PT, "Just the metformin for my sugar.", (5, 9)),
            (DOC, "I'd like to get an ECG today and some blood work.", (1, 2)),
            (DOC, "I'm not starting any new medication until we see those results.", (2, 3)),
            (PT, "Okay. Thank you, doctor.", (8, 12)),
        ],
    },
    "dictation": {
        "title": "Doctor dictating a note",
        "gap": ["silence", "room", "hum"],
        "turns": [
            (DOC, "Clinic note for Margaret Ellis, date of birth March fourth, nineteen fifty one.", (4, 8)),
            (DOC, "Seen today for follow up of high blood pressure.", (5, 9)),
            (DOC, "Blood pressure today is one forty two over eighty eight.", (6, 10)),
            (DOC, "She reports no chest pain and no headaches.", (5, 9)),
            (DOC, "She has not had any falls.", (6, 10)),
            (DOC, "Current medication is lisinopril ten milligrams once daily.", (5, 9)),
            (DOC, "No change to medication today.", (6, 10)),
            (DOC, "Plan is to recheck blood pressure in three months.", (8, 12)),
        ],
    },
    "nurse_voicemail": {
        "title": "Nurse's voicemail about a prescription",
        "gap": ["silence", "music", "room"],
        "turns": [
            (NURSE, "Hi, this is Karen, the nurse from Doctor Patel's office, calling for James.", (3, 6)),
            (NURSE, "Your blood test results came back and they look normal.", (3, 6)),
            (NURSE, "Doctor Patel wants you to keep taking the same dose of warfarin.", (4, 8)),
            (NURSE, "Please do not take any extra tablets.", (3, 6)),
            (NURSE, "If you have any questions, call us back on the clinic number. Bye now.", (8, 14)),
        ],
    },
    "halting_patient": {
        "title": "Patient with halting speech",
        "gap": ["silence", "room"],
        "turns": [
            (DOC, "Can you tell me what happened this morning?", (2, 3)),
            (PT2, "I woke up and my, my hand.", (5, 9)),
            (PT2, "It wouldn't hold the cup.", (6, 10)),
            (DOC, "Which hand was it?", (2, 3)),
            (PT2, "The right one.", (6, 10)),
            (PT2, "And my words. They wouldn't come out.", (7, 11)),
            (DOC, "How long did that last?", (2, 3)),
            (PT2, "Maybe ten minutes. Then it was better.", (8, 12)),
        ],
    },
    "emergency_call": {
        "title": "Emergency call",
        "gap": ["silence", "room", "hum"],
        "turns": [
            (NURSE, "Nine one one, what is the address of your emergency?", (2, 3)),
            (CALLER, "Twenty two Willow Lane. My father collapsed in the kitchen.", (2, 3)),
            (NURSE, "Is he awake? Is he breathing?", (5, 8)),
            (CALLER, "He's breathing. He's not answering me.", (2, 3)),
            (NURSE, "Okay. Help is on the way. Don't give him anything to eat or drink.", (6, 10)),
            (CALLER, "He takes pills for his heart. I don't know which ones.", (5, 9)),
            (NURSE, "That's fine. Stay with him and tell me if anything changes.", (9, 13)),
        ],
    },
    "pharmacy_call": {
        "title": "Pharmacy call with hold music",
        "gap": ["music"],
        "turns": [
            (NURSE, "Thanks for calling Riverside Pharmacy, please hold.", (8, 12)),
            (NURSE, "Hi, sorry about the wait. How can I help?", (2, 3)),
            (PT, "I'm calling about my prescription for amoxicillin.", (2, 3)),
            (NURSE, "Let me look that up. One moment please.", (9, 13)),
            (NURSE, "Okay. That's five hundred milligrams, three times a day, for seven days.", (3, 5)),
            (NURSE, "It'll be ready after four o'clock.", (8, 12)),
        ],
    },
    # Whisper tends to repeat the line before a long pause. These put dosing
    # instructions right before the pauses, where a repeat changes the order.
    "er_orders": {
        "title": "ER doctor giving verbal orders",
        "gap": ["room", "hum", "silence"],
        "turns": [
            (PT2, "Bed four is a seventy two year old man with chest pain.", (2, 3)),
            (PT2, "Give aspirin, three hundred milligrams, by mouth.", (5, 9)),
            (PT2, "Give morphine, four milligrams, IV.", (7, 12)),
            (PT2, "Get an ECG and a troponin.", (3, 5)),
            (PT2, "Give another four milligrams of morphine if his pain is still above six.", (8, 13)),
        ],
    },
    "insulin_voicemail": {
        "title": "Clinic voicemail about insulin",
        "gap": ["silence", "music", "room"],
        "turns": [
            (NURSE, "Hi Maria, this is Karen from the diabetes clinic.", (2, 4)),
            (NURSE, "Your sugars have been running high in the evenings.", (3, 5)),
            (NURSE, "Doctor Patel wants you to increase your night time insulin by four units.", (6, 10)),
            (NURSE, "Start that tonight.", (4, 7)),
            (NURSE, "If your sugar goes below seventy, eat something and call us.", (8, 13)),
        ],
    },
    "child_dose_call": {
        "title": "Pharmacist on the phone about a child's dose",
        "gap": ["music", "silence"],
        "turns": [
            (NURSE, "Riverside Pharmacy, please hold.", (7, 11)),
            (NURSE, "Thanks for waiting. Your son's ibuprofen is ready.", (2, 3)),
            (CALLER, "How much do I give him?", (2, 3)),
            (NURSE, "Five milliliters, every six hours.", (6, 10)),
            (NURSE, "No more than four doses in a day.", (8, 13)),
        ],
    },
    # the dose order is the last thing said, where Whisper most often repeats
    "morphine_order": {
        "title": "ER doctor ordering morphine",
        "gap": ["room", "hum", "silence"],
        "turns": [
            (PT2, "Bed four is a seventy two year old man with chest pain.", (2, 3)),
            (PT2, "Get an ECG and a troponin.", (5, 9)),
            (PT2, "His pain is eight out of ten.", (4, 7)),
            (PT2, "Give morphine, four milligrams, IV.", (9, 14)),
        ],
    },
    "insulin_order": {
        "title": "Doctor ordering insulin on the ward",
        "gap": ["room", "silence"],
        "turns": [
            (DOC, "Mister Lewis in room twelve, his sugar is three hundred and ten.", (2, 3)),
            (DOC, "He hasn't eaten since lunch.", (4, 7)),
            (DOC, "Give ten units of rapid acting insulin now.", (9, 14)),
        ],
    },
}


def speak(voice, text):
    with tempfile.TemporaryDirectory() as d:
        aiff = Path(d) / "t.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        return load(str(aiff))


def build(scenario, seed, speech_cache, scale=1.0):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    kind = rng.choice(scenario["gap"])
    parts = []
    for voice, text, (lo, hi) in scenario["turns"]:
        if (voice, text) not in speech_cache:
            speech_cache[voice, text] = speak(voice, text)
        parts += [speech_cache[voice, text], filler(kind, scale * rng.uniform(lo, hi), noise)]
    x = np.concatenate(parts)
    # room tone under everything, so speech and gaps don't sit on digital silence
    x = x + filler("room", len(x) / SR + 0.01, noise)[:len(x)]
    truth = " ".join(t for _, t, _ in scenario["turns"])
    return x.astype(np.float32), truth, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="stretch every pause")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "found.json"
    found = json.loads(manifest.read_text()) if manifest.exists() else []
    for name, sc in SCENARIOS.items():
        if args.only and name not in args.only:
            continue
        cache = {}
        for v in range(args.start, args.start + args.variants):
            x, truth, kind = build(sc, zlib.crc32(f"{name}{v}".encode()), cache, args.scale)
            path = OUT / f"{name}_{v}.wav"
            save(path, x)
            # transcribe the saved file, exactly as an upload would be read
            x = load(str(path))
            keep = False
            for m in MODELS:
                said = whisper_transcribe(x, m)
                tags = strict_label(said, truth)
                inv = invented_words(tags)
                if inv < 3:
                    continue
                r = check(x, said)
                invented = [w for w, t in zip(said.split(), tags) if t == "inserted" or t.startswith("dup:")]
                false = [w["word"] for w, t in zip(r["words"], tags) if t == "ok" and w["verdict"] == "unheard"]
                found.append({
                    "file": path.name, "scenario": name, "title": sc["title"], "gap": kind,
                    "seconds": round(len(x) / SR, 1), "model": m, "scale": args.scale,
                    "invented": " ".join(invented),
                    "struck": [c["text"] for c in r["claims"]],
                    "invented_struck": sum(w["verdict"] == "unheard" for w, t in zip(r["words"], tags)
                                           if t == "inserted" or t.startswith("dup:")),
                    "invented_total": len(invented),
                    "false_strikes": false,
                    "truth": truth, "whisper": said,
                })
                keep = True
                print(f"{path.name} {m}: invented {invented!r}", flush=True)
            if not keep:
                path.unlink()
            print(f"done {name}_{v}", flush=True)
    manifest.write_text(json.dumps(found, indent=1))
    print(f"{len(found)} hallucinating transcripts in {len({f['file'] for f in found})} clips")


if __name__ == "__main__":
    main()
