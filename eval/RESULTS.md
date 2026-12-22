# Results, 5 Dec 2026

Run with `python eval/score.py` (tuning set) and `EW_CLIPS=eval/heldout python eval/score.py` (held-out set).

## Setup

Clips are synthetic: macOS `say` voices reading three short sentences, with 8 to 10 seconds of silence, pink noise, brown noise, mains hum or a pulsing tone between sentences. Each clip was transcribed with faster-whisper tiny.en, base.en and small.en (int8, CPU, no VAD filter).

A transcript word is **hallucinated** when it doesn't line up with the script that was actually spoken (difflib over normalised words; respellings like "pick up" / "pickup" or "6" / "six" count as correct). When Whisper writes a sentence twice, either copy can be called the hallucinated one, so repeats are scored as a pair.

A word counts as **flagged** when Earwitness marks it `unheard`. Words marked `unclear` are not counted.

The **injected** rows use the true script with one made-up sentence spliced in at a random sentence boundary.

## Tuning set (20 clips, one default voice, 60 transcripts)

Thresholds were adjusted while looking at this set, so these numbers are optimistic.

| | hallucinated words | caught | precision | recall | real words wrongly flagged |
|---|---:|---:|---:|---:|---:|
| Whisper output | 56 | 53 | 0.82 | 0.95 | 0.9% (12 of 1307) |
| injected sentence | 122 | 120 | 0.92 | 0.98 | 2.3% |

## Held-out set (20 clips, 6 other voices, new scripts, never tuned on)

Voices: Daniel (en-GB), Karen (en-AU), Moira (en-IE), Rishi (en-IN), Tessa (en-ZA), Grandpa (en-US).

| | hallucinated words | caught | precision | recall | real words wrongly flagged |
|---|---:|---:|---:|---:|---:|
| Whisper output | 119 | 104 | 0.87 | 0.87 | 1.4% (16 of 1131) |
| injected sentence | 122 | 116 | 0.92 | 0.95 | 2.6% |

## What this does not show

- All speech is synthetic. Real recordings have breaths, crosstalk, reverb and disfluent speech that TTS doesn't.
- 40 clips is small. Treat the numbers as a sanity check, not a benchmark.
- Mishearings where one word is swapped for a similar one ("Plan" -> "Plant") mostly aren't flagged. The tool targets text with no sound behind it, not every recognition error.
- A short hallucinated word glued to the start of real speech (Whisper's habit of adding "The") is often marked `unclear` rather than `unheard`.

## Which parts matter (ablation)

`eval/ablation.py` and `eval/ablation_libri.py` compare the detector with simpler ways of doing the same job.

- **whisper_vad**: Whisper's own word timestamps, flagged when the voice detector hears nobody. The obvious approach.
- **forced**: standard forced alignment. Every word must be placed, with no skip edges or free gaps, and the same verdict rules.
- **no_letters**: Earwitness's alignment and voice check, ignoring the per-letter evidence.

Held-out synthetic clips, real Whisper output (hallucinations sit in long pauses):

| method | caught | precision | real words wrongly flagged |
|---|---:|---:|---:|
| whisper_vad | 147/154 | 0.74 | 51 (4.4%) |
| forced | 145/154 | 0.97 | 5 (0.4%) |
| no_letters | 141/154 | 0.91 | 14 (1.2%) |
| full | 147/154 | 0.94 | 9 (0.8%) |

LibriSpeech dev-clean-2, continuous read speech with no pauses to hide in. A made-up sentence was spliced into the human transcript of 150 random clips:

| method | caught | precision | real words wrongly flagged |
|---|---:|---:|---:|
| forced | 185/940 (20%) | 0.69 | 85 (3.0%) |
| no_letters | 916/940 (97%) | 0.92 | 80 (2.8%) |
| full | 907/940 (96%) | 0.93 | 73 (2.6%) |

Whisper's real hallucinations on the same set (tiny and base, 97 hallucinated words, mostly single words like "a" and "the"):

| method | caught | real words wrongly flagged |
|---|---:|---:|
| forced | 24/97 | 0 |
| no_letters | 52/97 | 0 |
| full | 44/97 | 0 |

Rerun on 20 Dec 2026 with the current verdict rules (`settle()` and `repeats()` in `earwitness/check.py`). What this says: when hallucinations sit in silence, almost any alignment finds them, and Whisper's own timestamps do too, at about five times the false flags. Standard forced alignment with the same verdict rules does as well as Earwitness here (fewer false flags, slightly fewer catches). When there is no silence, standard forced alignment smears the hallucinated words over real speech and misses four out of five. The skip edges in the alignment graph are what make the difference. The per-letter evidence adds little on top of the voice check in these tests.

## Misspelt medicine names

`python eval/terms.py`

A transcript word that is not English and looks like a drug name (`earwitness/drugs.txt`, 197 common generics) is rescored against the audio: Earwitness suggests the drug only if its spelling fits the same stretch of sound at least 3 nats better than the transcript's word.

- Child's dose sample: Whisper tiny writes "eye-guprofen". "IBUPROFEN" scores -24.2 over that audio, "EYEGUPROFEN" -36.4, the next closest drugs -68 or worse. Suggested: ibuprofen.
- False alarms on LibriSpeech (no medicine names): 2,178 Whisper transcripts, 40,340 words. 106 words in 100 transcripts were close enough to a drug name to be rescored; 0 got a drug suggested.
