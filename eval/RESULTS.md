# Results, 5 Dec 2026

Run with `python eval/score.py` (tuning set) and `EW_CLIPS=eval/heldout python eval/score.py` (held-out set).

## Setup

Clips are synthetic: macOS `say` voices reading three short sentences, with 8 to 10 seconds of silence, pink noise, brown noise, mains hum or a pulsing tone between sentences. Each clip was transcribed with faster-whisper tiny.en, base.en and small.en (int8, CPU, no VAD filter).

A transcript word is **invented** when it doesn't line up with the script that was actually spoken (difflib over normalised words; respellings like "pick up" / "pickup" or "6" / "six" count as correct). When Whisper writes a sentence twice, either copy can be called the invented one, so repeats are scored as a pair.

A word counts as **flagged** when Earwitness marks it `unheard`. Words marked `unclear` are not counted.

The **injected** rows use the true script with one made-up sentence spliced in at a random sentence boundary.

## Tuning set (20 clips, one default voice, 60 transcripts)

Thresholds were adjusted while looking at this set, so these numbers are optimistic.

| | invented words | caught | precision | recall | real words wrongly flagged |
|---|---:|---:|---:|---:|---:|
| Whisper output | 56 | 53 | 0.82 | 0.95 | 0.9% (12 of 1307) |
| injected sentence | 122 | 120 | 0.92 | 0.98 | 2.3% |

## Held-out set (20 clips, 6 other voices, new scripts, never tuned on)

Voices: Daniel (en-GB), Karen (en-AU), Moira (en-IE), Rishi (en-IN), Tessa (en-ZA), Grandpa (en-US).

| | invented words | caught | precision | recall | real words wrongly flagged |
|---|---:|---:|---:|---:|---:|
| Whisper output | 119 | 104 | 0.87 | 0.87 | 1.4% (16 of 1131) |
| injected sentence | 122 | 116 | 0.92 | 0.95 | 2.6% |

## What this does not show

- All speech is synthetic. Real recordings have breaths, crosstalk, reverb and disfluent speech that TTS doesn't.
- 40 clips is small. Treat the numbers as a sanity check, not a benchmark.
- Mishearings where one word is swapped for a similar one ("Plan" -> "Plant") mostly aren't flagged. The tool targets text with no sound behind it, not every recognition error.
- A short invented word glued to the start of real speech (Whisper's habit of adding "The") is often marked `unclear` rather than `unheard`.
