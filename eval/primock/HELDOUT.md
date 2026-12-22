# PriMock57, held-out consultations

Everything that was tuned on real conversation (settle(), repeats(), doubles(), the long-recording anchors, the second opinion's rescue) was looked at on day 1 only. Days 2 to 5, 42 consultations and 6.2 hours, were only ever scored. This reruns real_report.py on those days three ways and writes eval/primock/HELDOUT.md.

Columns as in REPORT.md: a passage is 3 or more invented words in a row; *false alarms* are runs of struck words the human transcript confirms were said.

## Earwitness alone (the main demo)

| model | hallucinated passages | caught | partly struck | missed | words in passages caught | 1-2 word insertions (caught) | false alarms: 1 word | 2 words | 3+ words | per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny.en | 10 | 7 | 2 | 1 | 42/67 | 284 (14) | 72 | 21 | 7 | 16 (1.1 of 3+) |
| base.en | 0 | 0 | 0 | 0 | 0/0 | 224 (8) | 83 | 27 | 10 | 19 (1.6 of 3+) |
- **tiny.en**: 6 of 8 events caught

## with FastConformer CTC as second opinion (the FRONTIER demo)

| model | hallucinated passages | caught | partly struck | missed | words in passages caught | 1-2 word insertions (caught) | false alarms: 1 word | 2 words | 3+ words | per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny.en | 10 | 9 | 1 | 0 | 54/67 | 284 (21) | 28 | 23 | 8 | 10 (1.3 of 3+) |
| base.en | 0 | 0 | 0 | 0 | 0/0 | 224 (13) | 31 | 30 | 9 | 11 (1.5 of 3+) |
- **tiny.en**: 8 of 8 events caught

## with Parakeet TDT 0.6B as second opinion

| model | hallucinated passages | caught | partly struck | missed | words in passages caught | 1-2 word insertions (caught) | false alarms: 1 word | 2 words | 3+ words | per hour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny.en | 10 | 9 | 1 | 0 | 53/67 | 284 (20) | 18 | 16 | 5 | 6 (0.8 of 3+) |
| base.en | 0 | 0 | 0 | 0 | 0/0 | 224 (12) | 16 | 21 | 3 | 6 (0.5 of 3+) |
- **tiny.en**: 8 of 8 events caught

