> The generated video (`node video/record.mjs`, output in `video/out/earwitness-demo.mp4`) needs no narration: captions explain each step and `video/music.py` writes an original score under it. It leads with the child's dose sample. This script is the older live-recording plan.

# Demo video script (about 2 minutes)

Check the FRONTIER//26 rules for a length limit before recording; this runs about 2:00 and can drop scene 5 to get to 1:30.

**Setup before recording**
- Start the app: `python -m uvicorn earwitness.server:app --port 8731`, open http://127.0.0.1:8731, browser at 1440 px wide, zoom 100%, bookmarks bar hidden.
- Run the Stroke patient sample once before recording so the Whisper model is loaded and the first take isn't slow.
- Record the screen with QuickTime (File > New Screen Recording) with system audio on, so the clip's audio is in the video. Record the voiceover separately if that's easier and lay it over.
- Have `docs/SUBMISSION.md` open in a second tab for the numbers slide, or make a single plain slide with the two tables.

---

## 1. The problem (0:00 to 0:20)

**Screen:** the setup page, Stroke patient card selected.

**Say:**
> Hospitals, call centres and courts now use AI to transcribe speech, and most of it runs on OpenAI's Whisper. Whisper has a known failure: when the audio goes quiet, it sometimes keeps writing. Researchers at Cornell found invented text in 1.4% of its transcripts, and more than a third of those inventions were harmful.

## 2. A transcript that looks fine (0:20 to 0:45)

**Screen:** click **Transcribe with Whisper** (Whisper size: base). The Step 1 screen appears with the plain transcript.

**Say:**
> This is a one-minute recording of a patient describing stroke symptoms, with the long pauses that are normal for them. Here's Whisper's transcript. It reads fine. Nothing on this page tells you which sentences were actually said, and a doctor signing this note has no time to listen to the whole recording again.

**Do:** slowly move the cursor along the last line, ending on "Then it was better. I don't know."

## 3. Earwitness checks it (0:45 to 1:10)

**Screen:** click **Check it against the audio**. The report appears: "One passage in this transcript has no sound behind it."

**Say:**
> Earwitness checks every word against the sound. "I don't know." is struck out. The patient never said it.

**Do:** click the play button on the "I don't know." card in **What to check**. Let the silence play for two seconds.

**Say (over the silence):**
> That's what's behind it: nothing. Whisper put words in a patient's mouth.

**Do:** click the struck word "know." to open its card (voice detected 0%), then click a real word like "cup" and let it play.

## 4. How it works (1:10 to 1:35)

**Screen:** scroll to the waveform. Point at the red block, then the dark speech.

**Say:**
> Earwitness doesn't trust Whisper's own timing. A second speech model listens to the audio on its own, and an alignment algorithm we wrote from scratch places every letter of the transcript on the sound. It's allowed to leave out words that don't fit, so an invented sentence can't hide by stealing time from real speech. The obvious shortcut, using Whisper's own timestamps, wrongly flags three times as many real words. On continuous speech, standard alignment misses four in five invented words. Ours catches 97%.

## 5. The numbers (1:35 to 1:55)

**Screen:** the results slide (the "Impact, measured" table from SUBMISSION.md).

**Say:**
> We tested it on 360 Whisper transcripts of real people with natural pauses. Whisper invented text in 28 of them. Earwitness flagged all 28, struck 90% of the invented words, and wrongly struck only 4 of more than 19,000 real ones.

## 6. Close (1:55 to 2:05)

**Screen:** back to the report, click **Corrected** to show the clean transcript.

**Say:**
> Earwitness works on any transcript, from any service, and runs on a laptop. Whisper tells you what was said. Earwitness tells you what wasn't.

---

## If something goes wrong while recording

- If Whisper comes back with no invented text (it occasionally does), click **Start over** and transcribe again. The Stroke patient sample has reproduced on every run so far.
- Backup clip: **Nurse's voicemail** with Whisper small. It repeats "Please do not take any extra tablets" over hold music. Small takes about 7 seconds to transcribe, so trim the wait in editing.
- Don't use the SIMULATED dictation in the main video unless you say on screen that the sentence was added by hand.
