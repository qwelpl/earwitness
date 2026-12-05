# Earwitness

Speech-to-text models sometimes write sentences nobody said. Koenecke et al. ("Careless Whisper", FAccT 2024) found invented text in about 1% of Whisper transcriptions, and 38% of those inventions were harmful: made-up violence, false associations, false authority. It happens most when there are long pauses, which is common for people with aphasia. In medical, legal and caseworker transcripts these sentences look exactly like the real ones.

![Earwitness striking a sentence Whisper invented at the end of a witness statement](docs/screenshot.png)

Earwitness takes an audio file and a transcript (from Whisper here, or pasted from any service) and checks every word against the sound. Words with nothing in the audio behind them are struck through in red, with a note saying where they'd have to be and what the audio there actually contains.

FRONTIER//26, SHIP track.

## How it works

1. **A second, independent listener.** wav2vec2-base-960h (character CTC model, 4-bit ONNX, runs on CPU) turns the audio into per-letter probabilities every 20 ms. It never sees the transcript.
2. **Forced alignment that is allowed to give up.** A CTC Viterbi aligner written for this project (`earwitness/align.py`) places the transcript's letters on that timeline. Two additions over plain forced alignment:
   - gap states between words can absorb any audio at a fixed cost, so speech missing from the transcript doesn't drag real words out of place;
   - any word can be skipped at a per-letter cost. Real words are cheap to place, so they get placed. Invented words would have to be forced onto silence or someone else's speech, which costs more than skipping, so they get skipped and nothing else moves.
3. **Letter evidence.** For each placed letter: probability of that letter at its best frame relative to the most likely symbol there. Heard letters score near 1, letters forced onto silence near 0.
4. **Voice check.** Silero VAD says whether anyone is talking where each word ended up (read with a small lag, since it reacts late at speech onsets).
5. **Verdict.** A word is `unheard` if the aligner skipped it and the stretch it belongs to has no speech left unexplained, or if it landed on audio with no voice and weak letters. Weak letters on clear speech only make it `unclear`: the character model spells badly ("eight" comes out as "AY"), so that alone proves nothing.

Whisper's own timestamps and confidences are never used. The check is independent of the model that wrote the transcript.

## Results

Synthetic test clips (macOS voices, noise and music in the pauses), real Whisper tiny/base/small output. Held-out set: 6 voices and scripts never used for tuning.

| held-out set | invented words | caught | precision | real words wrongly flagged |
|---|---:|---:|---:|---:|
| Whisper output | 119 | 104 (87%) | 0.87 | 1.4% |
| one made-up sentence spliced in | 122 | 116 (95%) | 0.92 | 2.6% |

Method, tuning-set numbers and caveats: [eval/RESULTS.md](eval/RESULTS.md). All speech in the test set is synthetic; real recordings will be harder.

Checking a 35 s clip takes about 2 s on an M-series laptop CPU, plus Whisper time if it transcribes too.

## Run it

```
pip install -r requirements.txt
python get_models.py          # ~92 MB into ./models
python -m uvicorn earwitness.server:app --port 8731
```

Open http://127.0.0.1:8731. Pick a sample, open a file, or record from the mic. Either let Whisper transcribe it here or paste a transcript you already have (try adding a sentence nobody said). `space` plays, `n`/`p` jump between struck passages, clicking a word plays its exact stretch of audio.

Command line:

```
python -m earwitness clip.wav                      # transcribe with whisper base.en, then check
python -m earwitness clip.wav -m small.en
python -m earwitness clip.wav -t @transcript.txt   # check an existing transcript
```

Tests: `python -m pytest tests`. Evaluation: `python eval/make_clips.py && python eval/whisper_runs.py tiny.en base.en small.en && python eval/score.py` (needs macOS for `say`).

## Limitations

- English only (the acoustic model is English-only).
- Audio is aligned in one pass; past a few minutes memory use grows (states x frames). Long recordings should be checked in chunks.
- Swapped words that sound alike ("Plan" / "Plant") are mostly not flagged. This finds text with no sound behind it, not every recognition error.
- A short invented word right before real speech (Whisper likes to add "The") is often only `unclear`.
- Everything is tested on synthetic speech so far.

## Built during FRONTIER//26

All code in this repo was written during the event (4 to 11 Dec 2026).

Third-party parts: [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) (Meta, Apache-2.0; ONNX export by Xenova), [Silero VAD](https://github.com/snakers4/silero-vad) (MIT), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) running OpenAI Whisper weights (MIT), onnxruntime, PyAV, FastAPI. Fonts: Source Serif 4 and Public Sans (SIL OFL, licences in `web/fonts`).

AI disclosure: Claude (Anthropic) was used as a coding assistant during development.
