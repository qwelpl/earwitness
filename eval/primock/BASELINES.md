# A second recognizer alone, on the held-out consultations

The obvious alternative to Earwitness is to run a second speech recognizer over the whole recording and strike every Whisper word it didn't also write. This does that with the same second model the FRONTIER demo uses (FastConformer CTC), on the 42 held-out PriMock57 consultations, and scores the struck words with real_report.py exactly as eval/heldout_calls.py scores Earwitness. Two versions: strike every unmatched word, or only runs of 3 or more unmatched words (the size of a passage).

Compare with eval/primock/HELDOUT.md (Whisper tiny.en, same 42 consultations). Earwitness alone catches 6 of the 10 invented passages at 7 false alarms an hour, and with the second opinion 9 of 10 at 6 an hour.

## Strike every Whisper word the second model didn't write

| model | hallucinated passages | caught | partly struck | missed | words in passages caught | 1-2 word insertions (caught) | false alarms: 1 word | 2 words | 3+ words | per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny.en | 10 | 10 | 0 | 0 | 63/67 | 284 (176) | 1455 | 413 | 161 | 329 (26.1 of 3+) |
- **tiny.en**: 8 of 8 events caught

## Strike only runs of 3 or more such words

| model | hallucinated passages | caught | partly struck | missed | words in passages caught | 1-2 word insertions (caught) | false alarms: 1 word | 2 words | 3+ words | per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny.en | 10 | 9 | 0 | 1 | 61/67 | 284 (60) | 0 | 0 | 161 | 26 (26.1 of 3+) |
- **tiny.en**: 7 of 8 events caught

