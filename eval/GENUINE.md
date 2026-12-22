# Earwitness on genuine, unscripted conversation

The Santa Barbara Corpus of Spoken American English (Du Bois et al. 2000-2005,
CC BY-ND 3.0 US, openslr.org/155): 60 recordings of real talk, nothing acted.
Family dinners, work, classes, a vet's office, and two real medical visits
(a dietician with a diabetes patient, an orthopedist with a knee injury).
23.3 hours, many speakers at once, often far from the microphone. Each has a
careful human transcript with timings.

Whisper tiny transcribed each whole recording, as the app does. Earwitness
checked it with the FRONTIER demo's settings (FastConformer second opinion).
Run with `eval/sbcsae.py` and `eval/real_calls.py --set sbcsae`. The results
files hold the corpus's transcripts, so they stay out of this repo.

## What was tuned

Four recordings (SBC002 to SBC005) were used to find and fix problems:
Whisper's segment times now keep long alignments on track, and one or two
words squeezed between heard words are marked unclear instead of struck. The
numbers below leave those four out. The same changes left the 42 held-out
PriMock57 consultations at 9 of 10 invented passages caught, with false alarms
down from 10 to 6 an hour.

## Results on the other 56 recordings (21.8 hours)

| | |
|---|---|
| False alarms (struck words the human transcript confirms were said) | 12 an hour, 5 of them 3+ words |
| Real words wrongly struck | 2,588 of about 191,000 (1.6%) |

Whisper writes many passages that match nothing in the human transcript.
Most are real speech it misheard, not invention. A random sample of 80 of
them was labeled by hand from the human transcript, before looking at what
Earwitness did (3 were too unclear to call):

| | passages | struck by Earwitness |
|---|---:|---:|
| Invented by Whisper (repeat loops, made-up sentences) | 14 | 8 |
| Real speech, misheard | 62 | 14 |
| Real, transcribed right | 1 | 0 |

So on genuine conversation Earwitness catches a bit over half of what Whisper
invents, against 9 of 10 on the mock consultations. Busy rooms are its weak
spot.

## The two real medical visits (0.6 hours)

Whisper invented no passage of 3 or more words in either visit. Earwitness
raised 3 false alarms an hour there, none longer than two words, and struck
0.2% of real words.
