# Earwitness

**Finds the sentences in a transcript that nobody said.**

## Inspiration

Speech-to-text is now in clinics, call centres, courtrooms and newsrooms, and most of it runs on OpenAI's Whisper. Whisper has a failure that's easy to miss: when the audio goes quiet, it sometimes keeps writing. The sentences it hallucinates are fluent, correctly punctuated, and look exactly like the real ones.

Researchers at Cornell ("Careless Whisper", ACM FAccT 2024) found hallucinated text in 1.4% of Whisper transcriptions, and 38% of those hallucinations were harmful: made-up violence, false associations, false authority. It happened more for people with aphasia, who pause longer when they speak.

A doctor signing an AI-written visit note, or a lawyer reading an interview transcript, has no way to tell which sentences came from the audio without listening to the whole recording again. That defeats the point of a transcript. We wanted a tool that checks every word against the sound and points at the ones with nothing behind them.

## What it does

Upload a recording (or record one in the browser). Whisper transcribes it, and you see its transcript as you normally would: clean and confident. Then Earwitness checks it against the audio.

- Words with no sound behind them are crossed out in red.
- A list of "what to check" gives each hallucinated passage, its time, and what's actually there ("Nobody is talking there").
- Click any word to hear its exact slice of audio and see the evidence: whether a voice was detected, what an independent speech model heard, and how well each letter matched.
- A corrected view shows the transcript with the hallucinated text removed.
- Misspelt medicine names get caught too. Whisper writes "eye-guprofen"; it isn't a word, and scoring "ibuprofen" against the same stretch of audio fits far better, so Earwitness suggests it. On 40,340 words of LibriSpeech it suggested a drug 0 times.

It also works on transcripts from any other service: paste the text instead of using Whisper. We tested that on two other speech-to-text systems, below.

In our main demo, a pharmacist tells a parent how to give their son ibuprofen: "Five milliliters, every six hours. No more than four doses in a day." Whisper adds "5 milliliters in a day." Nobody said it, and it contradicts the real dose. Earwitness crosses it out, and playing that moment gives you silence.

## Impact, measured

We didn't want to rely on one hand-picked example, so we measured how often this happens and how much Earwitness catches.

**Real voices with pauses.** We took 120 recordings of real people reading (LibriSpeech, with human-checked transcripts) and put 4 to 12 seconds of silence, room noise, hum or music between their sentences, the way real conversations, voicemails and dictations have gaps. Every recording was transcribed by three sizes of Whisper: 360 transcripts, 4.4 hours of audio. The same speech without the gaps was the control.

| | Transcripts where Whisper hallucinated text | Hallucinated words | Caught by Earwitness | Real words wrongly flagged |
|---|---:|---:|---:|---:|
| With pauses | **28 of 360 (7.8%)** | 314 | **284 (90%)** | **4 of 19,118** |
| No pauses (control) | 1 of 360 | 23 | 3 | 0 |

- Pauses are what trigger it: 28 hallucinating transcripts with gaps, 1 without.
- Bigger isn't safer. The most accurate Whisper we tried hallucinated text most often (12% of transcripts).
- Earwitness flagged all 28 hallucinating transcripts. In 23 of them it caught at least 80% of the hallucinated words.
- Whisper's hallucinations included "Thank you very much.", "See you next time.", "We will be back in a few minutes." and whole repeated sentences.

**Medical and emergency scenarios.** We scripted one- to two-minute clinic visits, a stroke patient with halting speech, a nurse's voicemail about warfarin, a 911 call and a pharmacy call, with realistic pauses. Whisper hallucinated text in 14 of 48 clips: an "I don't know." in a stroke patient's answers, a repeated "Please do not take any extra tablets", a repeated dispatcher line. Earwitness flagged every one of them.

**Dosing instructions.** Whisper's usual failure is repeating or continuing the last thing said into a pause, so we scripted calls and verbal orders that put a dose right before one: ER orders, an insulin change, a child's ibuprofen, a morphine order. Whisper hallucinated text in 12 of 72 clips. Two of those changed the medicine:

- On the pharmacy call, after "5 milliliters, every 6 hours. No more than 4 doses in a day.", Whisper wrote "5 milliliters in a day."
- After "Give morphine, 4 milligrams, IV." for a 72-year-old, Whisper wrote "4 milligrams, 5 milligrams, 5 milligrams, 5 milligrams, 5 milligrams".

Both reproduce every time through the app, and Earwitness caught every hallucinated word in both and flagged no real words. The other ten repeated a dosing line, or put "For more information visit www.beadaholique.com" into an ER doctor's orders; Earwitness flagged all of them. The voices in these clips are synthetic (macOS voices); every transcript is real, unedited Whisper output.

**Other speech-to-text models.** We ran the same 120 recordings through Moonshine (tiny and base) and Vosk (Kaldi, small English model) and scored them the same way.

| | Transcripts with hallucinated text | Caught by Earwitness | Real words wrongly flagged |
|---|---:|---:|---:|
| Whisper tiny, base, small | 28 of 360 | 284 of 314 words (90%) | 4 of 19,118 |
| Moonshine tiny and base | 0 of 240 | 1 of 12 words | 3 of 12,022 |
| Vosk small | 4 of 120 | 31 of 40 words (78%) | 6 of 6,295 |

Moonshine didn't invent text in the gaps; its failure is the opposite (tiny dropped 9% of the spoken words), so there Earwitness mostly had to stay quiet, and it did. Vosk filled 4 gaps with short noises written as words ("how huh huh"), and Earwitness flagged all 4. False flags stayed under 0.1% on every model. Only 4 non-Whisper hallucinations showed up, so the catch rate outside Whisper rests on few examples. Full table: `eval/other_models/REPORT.md`.

**A real consultation.** To check this isn't just synthetic voices, we took real GP consultations from PriMock57 (real clinicians, staff playing patients, CC BY 4.0) and added pauses between turns. In one, the patient says "I take the pill, Microgynon." once; after the doctor's next question Whisper writes "I take the pill micro-gion on a regular basis." again, into silence. It reproduces every time, and Earwitness flags the whole sentence. Real conversation is harder: it also flagged 3 single real words in that clip, which is why it says where to listen rather than deleting anything on its own.

## How we built it

Everything that does the checking was written from scratch during the event. We used three pretrained models as building blocks and wrote the algorithm that connects them.

1. **A second, independent listener.** wav2vec2 (a character-level speech model, 4-bit ONNX on CPU) listens to the audio 50 times a second and gives letter probabilities. It never sees the transcript, so it can't be talked into agreeing with it.
2. **An alignment that is allowed to give up.** This is the core, and we wrote it from scratch: a Viterbi aligner over the speech model's output that places every letter of the transcript on the audio timeline. Standard forced alignment has to place every word somewhere, so a hallucinated sentence gets spread across real speech and looks "heard". Ours has two additions:
   - **skip edges**: any word can be left out, at a cost that grows with its length. Real words are cheap to place, so they get placed. Hallucinated words would have to be forced onto silence or someone else's speech, which costs more than skipping, so they get skipped and nothing else moves.
   - **gap states** between words that absorb audio the transcript doesn't mention, so real words don't get pulled out of place.
3. **A voice check.** Silero VAD says whether anyone is talking where each word landed.
4. **The verdict.** A word is crossed out if the aligner skipped it and nothing in that stretch of audio is left unexplained, or if it landed where nobody is talking. Weak letters on clear speech only mark a word "unclear", because the speech model spells badly (it hears "eight" as "AY").

Earwitness never uses Whisper's own timestamps or confidence scores. The check is independent of the model that wrote the transcript, which is also why it works on transcripts from any service.

Stack: Python, onnxruntime, PyAV, FastAPI, faster-whisper; plain HTML, CSS and JavaScript with a canvas waveform. Runs on a laptop CPU: checking a 35-second clip takes about 2 seconds.

## Why not just use Whisper's timestamps?

The obvious way to build this is to take Whisper's word timestamps and flag any word where the voice detector hears nobody. We measured it against Earwitness on held-out clips (six voices, scripts we never tuned on, real Whisper output):

| Method | Hallucinated words caught | Real words wrongly flagged |
|---|---:|---:|
| Whisper's timestamps + voice check | 147 of 154 | **51 (4.4%)** |
| Earwitness | 141 of 154 | **17 (1.5%)** |

The shortcut catches about as much, but wrongly flags **three times as many real words**. Whisper's timestamps come from the same model that wrote the text, so they aren't independent evidence of what's in the audio. A checker that cries wolf on every page gets ignored.

We also tested standard forced alignment, without our skip edges, on continuous speech where a hallucinated sentence has no pause to hide in (a made-up sentence spliced into 150 real recordings):

| Method | Hallucinated words caught |
|---|---:|
| Standard forced alignment | **21%** |
| Earwitness | **97%** |

Standard alignment spreads the hallucinated words over the real speech around them and calls them heard. Letting the aligner leave a word out is what makes the difference.

## What already exists

We searched papers, GitHub and vendor documentation in December 2026. Whisper's hallucinations are an active research topic, but what's out there either works before the transcript exists or asks the same model to vouch for itself:

- **Cutting silence before transcribing** (voice detection, as in WhisperX) prevents some hallucinations. It can't check a transcript you already have, and research on non-speech hallucinations reports it doesn't remove them all.
- **Retraining or steering Whisper** (fine-tuning, steering its internal states, probing its decoder) reduces the rate in research settings. It changes one model; it doesn't tell you which lines of a given transcript to distrust.
- **Confidence-based classifiers** score Whisper's words with Whisper's own probabilities and timestamps. As our timestamp comparison above shows, the writer's own evidence isn't independent.
- **Re-transcribing and comparing**, as the Careless Whisper authors did, needs the original model and several runs, and hallucinated text sometimes repeats.
- **A person re-listening** works, but takes as long as the recording every time.

We found no product that takes a finished transcript, from any service, and marks the words with no sound behind them, with the stretch of audio you can play to confirm it. Earwitness does that with a second, independent speech model and an aligner that's allowed to skip.

## Challenges

- **Forced alignment lies politely.** Our first version used plain forced alignment, which shoved real words out of place to make room for hallucinated ones. Getting skip costs that keep real words placed but let hallucinated ones go took many rounds of tuning.
- **Spelling isn't sound.** The speech model writes "8" as "AY", and Whisper writes "Mr." for "mister". We had to convert numbers, acronyms and times into spoken form, and only trust missing letters when there's also no voice.
- **The voice detector reacts late.** Silero fires a fraction of a second after speech starts, which made the first word of every sentence look unspoken until we corrected for the lag.
- **Hallucinations are fragile.** Re-encoding a clip can make Whisper's hallucination appear or disappear, so every demo clip was re-checked through the real upload path.

## Accomplishments

- An evaluation we'd trust: a tuning set, a held-out set, real human voices, a no-pause control, and an ablation against simpler methods. Every number above can be regenerated with the scripts in `eval/`.
- 4 real words wrongly flagged out of 19,118, while catching 90% of what Whisper made up.
- A demo that makes the problem visible in five seconds: a clean-looking transcript, one click, and a crossed-out sentence sitting on silence.

## What we learned

The hard part wasn't detecting silence. It was making sure the evidence for each word is really that word's evidence. Most of the accuracy came from changing what the aligner is allowed to do, not from adding models.

## Limits

- Not ready for real conversations yet: on 57 real GP consultations (PriMock57) it caught 7 of 16 made-up passages and wrongly flagged 2 to 4% of real words. Whisper made up no doses there. Report: eval/primock/REPORT.md.
- English only.
- Tested on Whisper and 9 non-Whisper setups. Their hallucinations were filler runs and repetition loops, not fluent sentences; false flags rise next to loud hum and fan noise.
- The headline numbers come from read speech with added gaps. Real hold music is still untested.
- It finds text with no sound behind it, not every recognition error. Sound-alike swaps ("Euston" written as "Houston") aren't flagged.
- Very long recordings need to be checked in chunks.

## What's next

- Checking long recordings (hour-long visits and hearings) in chunks.
- Flagging likely mishearings where the independent listener hears something different.
- Running the whole check in the browser, so medical audio never leaves the device.

## Built with

python, onnxruntime, wav2vec2, silero-vad, faster-whisper, fastapi, pyav, javascript, html, css

AI disclosure: Claude (Anthropic) was used as a coding assistant. LibriSpeech and PriMock57 (both CC BY 4.0) were used for test speech.
