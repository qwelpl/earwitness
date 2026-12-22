"""Labels and scores eval/primock/runs.jsonl. Called by `real_calls.py report`.

Every Whisper word gets a tag from pauses.strict_label against the human
transcript (both speakers' utterances in start-time order, tags stripped), the
same labeler as the LibriSpeech eval. Natural conversation breaks a few of its
assumptions, so on top of it:

  unin       the word sits where the transcriber wrote <UNIN/> or
             <INAUDIBLE_SPEECH/>: speech was there but nobody wrote it down, so
             there is nothing to check the word against. Left out of scoring,
             like misheard words.
  filler     an "uh", "um", "mm" etc. the transcriber didn't write. Counted as real.
  reordered  overlapping turns come out of the time-ordered reference in a
             different order than Whisper writes them, so the diff calls one
             side inserted. A word that matches a reference word the diff left
             unmatched, from a turn within 15 s of it, counts as real (each
             reference word can be used once).
             The same goes for a sentence Whisper writes twice when both people
             really said it.
  manual     passages of 3+ invented words that survive the rules above were
             read against the reference by hand. manual.json (next to runs.jsonl)
             holds each decision and why: "real" (counted as real speech),
             "misheard" (Whisper garbled words that were said, left out like any
             misheard word) or "hallucination" (kept as invented).
"""
import difflib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from earwitness.text import tokenize  # noqa: E402
from pauses import strict_label  # noqa: E402
from real_calls import CODE, MODELS  # noqa: E402
from earwitness.check import resettle  # noqa: E402

SECOND = "--second-opinion" in sys.argv
from score import norm, tally  # noqa: E402

UNIN = "zzunin"
FILLERS = {"uh", "um", "umm", "uhm", "er", "erm", "ah", "eh", "hm", "hmm", "mm", "mhm", "mmhmm",
           "mm hmm", "uh huh", "uhhuh", "oh"}
NEAR = 15
REAL = ("ok", "filler", "reordered", "manual")
# the same for transcripts without timings, in reference words
NEAR_WORDS = 40
DRUGS = {l.strip() for l in (ROOT / "earwitness" / "drugs.txt").read_text().splitlines() if l.strip()}
DRUGS |= {"paracetamol", "ibuprofen", "codeine", "calpol", "gaviscon", "dioralyte", "microgynon",
          "antibiotic", "antibiotics", "inhaler", "pill", "pills", "tablet", "tablets", "medication",
          "medicine", "cream", "steroid", "steroids", "antihistamine", "antihistamines"}
NUMBER = re.compile(r"\d|\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                    r"fifteen|twenty|thirty|forty|fifty|hundred|thousand|half|once|twice|double|"
                    r"single)\b", re.I)
DOSE = re.compile(r"\b(mg|milligrams?|micrograms?|mls?|millilit(re|er)s?|grams?|units?|doses?|"
                  r"puffs?|drops?|teaspoons?|a day|daily|times|hourly|every)\b", re.I)
ADVICE = re.compile(r"\b(take|taking|stop|start|increase|reduce|avoid|drink|rest|call|come back|"
                    r"prescribe|prescription|go to|book|appointment|a&e|hospital|ambulance)\b", re.I)


def reference_tokens(turns):
    """Reference words with the turn each came from; unintelligible spans become a marker."""
    words, owner = [], []
    for k, u in enumerate(turns):
        raw = re.sub(r"<(UNIN|INAUDIBLE_SPEECH)/>", f" {UNIN} ", u["raw"])
        raw = re.sub(r"<[^>]*>", " ", raw)
        for w in tokenize(raw):
            words.append(w)
            owner.append(k)
    return words, owner


def word_times(segs):
    out = []
    for a, b, text in segs:
        out += [(a, b)] * len(tokenize(text))
    return out


def label_row(r, turns):
    ref, owner = reference_tokens(turns)
    hyp = tokenize(r["whisper"])
    tags = strict_label(r["whisper"], " ".join(ref))
    times = word_times(r["segments"])
    assert len(times) == len(hyp) == len(tags) == len(r["verdicts"]), r["name"]
    a = [norm(w) for w in ref]
    b = [norm(w) for w in hyp]
    unmatched, pos = [], [0] * len(b)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for j in range(j1, j2):
            pos[j] = min(i1 + j - j1, max(i1, i2 - 1))
        if op == "equal":
            continue
        unmatched += [i for i in range(i1, i2) if a[i] != UNIN]
        near_unin = UNIN in a[i1:i2] or (op == "insert" and UNIN in a[max(0, i1 - 1):i1 + 1])
        if near_unin:
            for j in range(j1, j2):
                if tags[j] == "inserted" or tags[j].startswith("dup:"):
                    tags[j] = "unin"
    free = set(unmatched)
    for j, t in enumerate(tags):
        if not invented(t):
            continue
        if b[j] in FILLERS:
            tags[j] = "filler"
            continue
        t0, t1 = times[j]
        timed = turns[0]["start"] is not None
        for i in sorted(free, key=lambda i: abs(i - pos[j])):
            u = turns[owner[i]]
            near = (u["end"] >= t0 - NEAR and u["start"] <= t1 + NEAR) if timed else abs(i - pos[j]) <= NEAR_WORDS
            if a[i] == b[j] and near:
                tags[j] = "reordered"
                free.discard(i)
                break
    return hyp, tags, times, (ref, pos)


def invented(t):
    return t == "inserted" or t.startswith("dup:")


def passages(hyp, tags):
    """Runs of consecutive invented words, with how many of them count (a
    repeated pair counts once)."""
    out, j = [], 0
    while j < len(tags):
        if not invented(tags[j]):
            j += 1
            continue
        k = j
        while k < len(tags) and invented(tags[k]):
            k += 1
        dups = Counter(t for t in tags[j:k] if t.startswith("dup:"))
        n = sum(t == "inserted" for t in tags[j:k]) + sum(v // 2 for v in dups.values())
        out.append((j, k, n))
        j = k
    return out


def twin_of(hyp, j, k):
    """The copy right before or after hyp[j:k] if Whisper wrote the same words twice."""
    bare = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in hyp]
    n = k - j
    near = list(range(j - n, max(-1, j - n - 30), -1)) + list(range(k, min(len(hyp) - n + 1, k + 30)))
    for i in near:
        if i >= 0 and bare[i:i + n] == bare[j:k]:
            return (i, i + n)
    return None


def invented_count(tags):
    n = sum(t == "inserted" for t in tags)
    dups = Counter(t for t in tags if t.startswith("dup:"))
    return n + sum(v // 2 for v in dups.values())


def ref_near(turns, t0, t1, at=None, pad=3):
    if turns[0]["start"] is None:
        ref, i = at
        return " ".join(w for w in ref[max(0, i - 15):i + 25] if w != UNIN)
    return " / ".join(f"{u['who'][0].upper()}: {u['text']}" for u in turns
                      if u["end"] >= t0 - pad and u["start"] <= t1 + pad)


def medical(text):
    words = {w.lower().strip(".,?!;:'\"") for w in text.split()}
    kinds = []
    if NUMBER.search(text):
        kinds.append("number")
    if DOSE.search(text):
        kinds.append("dose")
    if words & DRUGS:
        kinds.append("drug")
    if ADVICE.search(text):
        kinds.append("instruction")
    return kinds


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def overlap_at(turns, t):
    if turns[0]["start"] is None:
        return False
    return len({u["who"] for u in turns if u["start"] <= t <= u["end"]}) > 1


def report(data, folder):
    OUT = data.out
    rows = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]
    # with --second-opinion, add what eval/crosscheck_calls.py struck
    second, saved = {}, {}
    if SECOND:
        for d in map(json.loads, (OUT / f"second_opinion{os.environ.get('EARWITNESS_SECOND_TAG', '')}.jsonl").read_text().splitlines()):
            second[(d["name"], d["model"])] = d["struck"]
            saved[(d["name"], d["model"])] = d.get("rescued", [])
    # rows from before settle() existed are brought up to the current check
    name = {v: k for k, v in CODE.items()}
    for r in rows:
        if len(tokenize(r["whisper"])) == len(r["verdicts"]):
            new = resettle(r["whisper"], [name[c] for c in r["verdicts"]], r["speech"], r["starts"], r["ends"])
            for j in second.get((r["name"], r["model"]), []):
                new[j] = "unheard"
            for j in saved.get((r["name"], r["model"]), []):
                new[j] = "unclear"
            r["verdicts"] = "".join(CODE[v] for v in new)
    manual_path = OUT / "manual.json"
    manual = json.loads(manual_path.read_text()) if manual_path.exists() else {}
    turns_of = {}
    found, false_flags, review, aside = [], [], [], []
    per = {m: {"rows": 0, "words": 0, "seconds": 0, "hal": 0, "pairs": [], "rule": Counter(),
               "whisper_s": 0, "check_s": 0, "short": 0, "short_caught": 0,
               "alarms": Counter()} for m in MODELS}
    alarms = []
    for r in rows:
        if r["name"] not in turns_of:
            turns_of[r["name"]] = data.reference(folder, r["name"])
        turns = turns_of[r["name"]]
        hyp, tags, times, (ref, pos) = label_row(r, turns)
        flags = [v == "x" for v in r["verdicts"]]
        for j, k, n in passages(hyp, tags):
            if n < 3:
                continue
            key = f"{r['name']} {r['model']} {j}"
            said = " ".join(hyp[j:k])
            decision = manual.get(key)
            if decision is None:
                review.append({"key": key, "whisper": said, "at": mmss(times[j][0]),
                               "context": " ".join(hyp[max(0, j - 12):j]) + " [[" + said + "]] " +
                               " ".join(hyp[k:k + 12]),
                               "reference": ref_near(turns, times[j][0], times[k - 1][1], (ref, pos[j]))})
            elif decision["verdict"] != "hallucination":
                aside.append({"key": key, "at": mmss(times[j][0]), "whisper": said, **decision,
                              "struck": " ".join(w for w, x in zip(hyp[j:k], r["verdicts"][j:k]) if x == "x")})
                for i in range(j, k):
                    tags[i] = "manual" if decision["verdict"] == "real" else "substituted"
        for t in tags:
            per[r["model"]]["rule"][t] += 1
        p = per[r["model"]]
        p["rows"] += 1
        p["words"] += len(hyp)
        p["seconds"] += r["seconds"]
        p["whisper_s"] += r["timings"]["whisper"]
        p["check_s"] += r["timings"]["check"]
        scored = [("ok" if t in ("filler", "reordered", "manual") else
                   "substituted" if t == "unin" else t, f) for t, f in zip(tags, flags)]
        p["pairs"] += scored
        if invented_count(tags) >= 3:
            p["hal"] += 1
        twins = []
        for j, k, n in passages(hyp, tags):
            if n < 3:
                continue
            said = " ".join(hyp[j:k])
            t0, t1 = times[j][0], times[k - 1][1]
            # Whisper often writes a real sentence twice. Which copy the labeler
            # calls invented is arbitrary, so striking either copy leaves the reader
            # with the sentence once: count the better of the two.
            own = sum(flags[j:k])
            twin = twin_of(hyp, j, k)
            if twin and sum(flags[twin[0]:twin[1]]) > own:
                twins.append(twin)
                flags_twin = flags[twin[0]:twin[1]]
                said_struck = " ".join(w for w, f in zip(hyp[twin[0]:twin[1]], flags_twin) if f)
                found.append({"name": r["name"], "model": r["model"], "start": t0, "end": t1,
                              "whisper": said, "invented": n, "struck": said_struck + " (other copy)",
                              "caught": min(sum(flags_twin), k - j),
                              "reference": ref_near(turns, t0, t1, (ref, pos[j])),
                              "medical": medical(said),
                              "note": manual.get(f"{r['name']} {r['model']} {j}", {}).get("why", "")})
                continue
            found.append({"name": r["name"], "model": r["model"], "start": t0, "end": t1,
                          "whisper": said, "invented": n,
                          "struck": " ".join(w for w, f in zip(hyp[j:k], flags[j:k]) if f),
                          "caught": sum(flags[j:k]), "reference": ref_near(turns, t0, t1, (ref, pos[j])),
                          "medical": medical(said),
                          "note": manual.get(f"{r['name']} {r['model']} {j}", {}).get("why", "")})
        for j, k, n in passages(hyp, tags):
            if n < 3:
                p["short"] += k - j
                p["short_caught"] += sum(flags[j:k])
        for j, k in runs(r["verdicts"]):
            if any(a <= j and k <= b for a, b in twins):
                continue
            if all(t in REAL for t in tags[j:k]):
                n = sum(v == "x" for v in r["verdicts"][j:k])
                p["alarms"][min(n, 3)] += 1
                if os.environ.get("EW_ALARM_LOG"):
                    with open(os.environ["EW_ALARM_LOG"], "a") as lf:
                        lf.write(json.dumps({"name": r["name"], "j": j, "k": k, "n": n, "words": hyp[j:k],
                                             "speech": r["speech"][j:k], "support": r["support"][j:k],
                                             "starts": r["starts"][j:k], "ends": r["ends"][j:k],
                                             "verdicts": r["verdicts"][j:k], "tags": tags[j:k]}) + "\n")
                if n >= 3:
                    st = r["starts"][j] or 0
                    alarms.append({"name": r["name"], "model": r["model"], "start": st,
                                   "text": " ".join(hyp[j:k]),
                                   "reference": ref_near(turns, st, r["ends"][k - 1] or st, (ref, pos[j])),
                                   "overlap": overlap_at(turns, st)})
        for i, (t, f) in enumerate(zip(tags, flags)):
            if f and t in REAL:
                st = r["starts"][i]
                false_flags.append({"name": r["name"], "model": r["model"], "word": hyp[i],
                                    "start": st, "support": r["support"][i], "speech": r["speech"][i],
                                    "tag": t, "overlap": st is not None and overlap_at(turns, st)})
    (OUT / "review.json").write_text(json.dumps(review, indent=1))
    write(data, per, found, false_flags, review, aside, alarms, len(data.names(folder)))


def runs(verdicts):
    """Stretches of unheard words as the app groups them into claims (unscored
    words in between don't break a claim)."""
    out, j = [], 0
    while j < len(verdicts):
        if verdicts[j] != "x":
            j += 1
            continue
        k = j
        while k < len(verdicts) and verdicts[k] in "x-":
            k += 1
        while verdicts[k - 1] == "-":
            k -= 1
        out.append((j, k))
        j = k
    return out


def write(data, per, found, false_flags, review, aside, alarms, total):
    OUT = data.out
    summary = {}
    md = [f"# {data.title}", "", data.intro, ""]
    partial = [f"{m} ({per[m]['rows']} of {total})" for m in MODELS if 0 < per[m]["rows"] < total]
    if partial:
        md += [f"**Partial:** {', '.join(partial)} finished before this report was written; "
               f"its rows cover only those recordings.", ""]
    lines = []
    for m in MODELS:
        p = per[m]
        if not p["rows"]:
            continue
        mine = [f for f in found if f["model"] == m]
        caught = sum(1 for f in mine if f["caught"] * 2 >= len(f["whisper"].split()))
        hrs = p["seconds"] / 3600
        a = p["alarms"]
        lines.append(f"- **{m}**: {len(mine)} hallucinated passages in {hrs:.1f} h, Earwitness catches "
                     f"{caught}. It also raises {sum(a.values()) / hrs:.0f} false alarms per hour "
                     f"({a[3] / hrs:.1f} per hour of 3+ words) on speech the reference confirms.")
    med = [f for f in found if f["medical"]]
    md += ["## Bottom line", "", getattr(data, "bottom", None) or
           "On natural conversation with nothing added, Whisper rarely invents whole passages, and the "
           "ones it does invent are mostly repetition loops (\"Bye. Bye. Bye.\", \"Nothing. Nothing.\") "
           "and stock phrases, not clinical content. Earwitness catches about half of them. The bigger "
           "problem was false alarms: the aligner skips short words (you, okay, of, the) in fast, "
           "continuous speech. `settle()` in `earwitness/check.py` now keeps one or two skipped words "
           "with someone audibly talking on both sides as *unclear* instead of striking them, and never "
           "strikes fillers; that cut false alarms about 4x here (it was tuned on day 1 only, and on the "
           "42 held-out consultations of days 2 to 5 it went from 158 to 52 an hour for tiny.en with the "
           "same passages caught). What is left still mostly sits in running speech" + (f"; only {sum(f['overlap'] for f in false_flags)} of {len(false_flags)} of those "
           "flags fall where both people are talking, so crosstalk is not the main cause" if data.timed else
           " (this transcript has no timings, so overlap can't be measured here)") + ". That is a "
           "weak result for real conversations and it should be read that way.", ""] + lines + [
           "", f"Hallucinated passages with a number, dose, drug or instruction: **{len(med)} of {len(found)}**.", ""]
    hrs = {m: per[m]["seconds"] / 3600 for m in MODELS if per[m]["rows"]}
    md += ["Runtime (CPU, shared machine): " + "; ".join(
        f"{m} Whisper {per[m]['whisper_s'] / 60:.0f} min, Earwitness {per[m]['check_s'] / 60:.0f} min for {hrs[m]:.1f} h of audio"
        for m in hrs) + ". The acoustic model and voice detector run once per recording and are reused "
        "for the other models in the same pass, so the first model's check time includes them "
        "(small.en ran in a later pass of its own).", ""]
    if review:
        md += [f"**{len(review)} passages still need a manual decision** (review.json).", ""]
    md += ["## Headline", "",
           "A transcript counts as hallucinating when it has 3 or more invented words (the "
           "LibriSpeech eval's rule). A word is flagged when its verdict is *unheard*. "
           "Misheard words and words over unintelligible audio are left out of precision and of "
           "the false-flag count.", "",
           "| model | " + getattr(data, "unit", "consultations") + " | audio | Whisper words | transcripts with 3+ invented words | "
           "invented words | caught | precision | real words wrongly flagged |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        p = per[m]
        if not p["rows"]:
            continue
        t = tally(p["pairs"])
        inv = t["tp"] + t["fn"]
        md.append(f"| {m} | {p['rows']} | {p['seconds'] / 3600:.1f} h | {p['words']} | {p['hal']} | {inv} | "
                  f"{t['tp']}/{inv} ({t['recall']:.0%}) | {t['precision']:.2f} | "
                  f"{t['fp']} ({t['false_flag_rate']:.1%}) |")
        summary[m] = {"consultations": p["rows"], "hours": round(p["seconds"] / 3600, 2),
                      "words": p["words"], "hallucinating_transcripts": p["hal"], **t,
                      "passages": sum(1 for f in found if f["model"] == m),
                      "tags": dict(p["rule"]),
                      "whisper_seconds": round(p["whisper_s"]), "check_seconds": round(p["check_s"])}

    md += ["", "### How the labels came out", "",
           "| model | ok | misheard | invented | filler | reordered (crosstalk) | over <UNIN/> | real by hand |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        c = per[m]["rule"]
        if per[m]["rows"]:
            inv = c["inserted"] + sum(v for k, v in c.items() if k.startswith("dup:"))
            md.append(f"| {m} | {c['ok']} | {c['substituted']} | {inv} | {c['filler']} | "
                      f"{c['reordered']} | {c['unin']} | {c['manual']} |")

    md += ["", "## By passage", "",
           "Word counts above are dominated by one- and two-word differences against a "
           "conversational reference. A reader acts on passages, so: a **hallucinated passage** "
           "is a run of 3+ invented words that survived the rules and a manual check (listed "
           "below). It is **caught** when Earwitness strikes at least half its words. When Whisper "
           "wrote a real sentence twice, which copy the labeler calls invented is arbitrary, so "
           "striking the other copy counts too (marked *other copy* below; 3 passages) and those "
           "strikes are not counted as false alarms. A **false "
           "alarm** is a claim (a run of struck words, as the app shows it) lying entirely on "
           "words the reference confirms.", "",
           "| model | hallucinated passages | caught | partly struck | missed | words in passages caught | "
           "1-2 word insertions (caught) | false alarms: 1 word | 2 words | 3+ words | per hour |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        p = per[m]
        if not p["rows"]:
            continue
        mine = [f for f in found if f["model"] == m]
        caught = sum(1 for f in mine if f["caught"] * 2 >= len(f["whisper"].split()))
        none = sum(1 for f in mine if f["caught"] == 0)
        w = sum(len(f["whisper"].split()) for f in mine)
        wc = sum(f["caught"] for f in mine)
        a = p["alarms"]
        hrs = p["seconds"] / 3600
        md.append(f"| {m} | {len(mine)} | {caught} | {len(mine) - caught - none} | {none} | {wc}/{w} | "
                  f"{p['short']} ({p['short_caught']}) | {a[1]} | {a[2]} | {a[3]} | "
                  f"{sum(a.values()) / hrs:.0f} ({a[3] / hrs:.1f} of 3+) |")
        summary[m].update({"passages_caught": caught, "passages_missed": none,
                           "short_insertions": p["short"], "short_caught": p["short_caught"],
                           "false_alarms": {str(k): v for k, v in a.items()}})
    # One repeat often comes out as two or three passages (the labeler splits it
    # around the words it matched). Rolled up per event: passages of the same
    # transcript less than 10 s apart, caught if half their words are struck.
    md += ["", "Per event (passages of one transcript under 10 s apart taken together):", ""]
    for m in MODELS:
        mine = sorted((f for f in found if f["model"] == m), key=lambda f: (f["name"], f["start"]))
        events = []
        for f in mine:
            if events and events[-1][-1]["name"] == f["name"] and f["start"] - events[-1][-1]["end"] < 10:
                events[-1].append(f)
            else:
                events.append([f])
        if not events:
            continue
        got = sum(1 for e in events if 2 * sum(f["caught"] for f in e) >= sum(len(f["whisper"].split()) for f in e))
        md.append(f"- **{m}**: {got} of {len(events)} events caught")
        summary[m]["events"] = len(events)
        summary[m]["events_caught"] = got
    if alarms:
        md += ["", "### False alarms of 3 or more words", "",
               "| consultation | model | at | struck stretch | reference around it | both talking |",
               "|---|---|---|---|---|---|"]
        for f in alarms:
            md.append(f"| {f['name'].replace('_consultation', ' c')} | {f['model']} | {mmss(f['start'])} | "
                      f"{f['text']} | {f['reference'][:200]} | {'yes' if f['overlap'] else ''} |")
    summary["false_alarms_3plus"] = alarms

    md += ["", "## Every hallucinated passage", "",
           "Runs of 3 or more consecutive invented words. Time is where Whisper's segment starts. "
           "*Medical* marks passages with a number, dose word, drug or instruction (auto-tagged; "
           "check them yourself in the columns).", "",
           "| consultation | model | at | Whisper wrote | reference around it | Earwitness struck | caught | medical |",
           "|---|---|---|---|---|---|---:|---|"]
    for f in found:
        md.append(f"| {f['name'].replace('_consultation', ' c')} | {f['model']} | {mmss(f['start'])} | "
                  f"{f['whisper']} | {f['reference'][:220]} | {f['struck'] or '-'} | "
                  f"{f['caught']}/{len(f['whisper'].split())} | {', '.join(f['medical']) or '-'} |")
    med = [f for f in found if f["medical"]]
    md += ["", f"{len(found)} passages, {len(med)} with medical content by the automatic tags.", ""]
    summary["passages"] = found
    summary["set_aside"] = aside
    if aside:
        md += ["## Passages set aside by hand", "",
               "Runs of 3+ words the labeler called invented, which reading the reference shows "
               "were said (real) or were said but garbled (misheard). Listed so they can be checked.", "",
               "| consultation, model, word | at | Whisper wrote | decision | why | Earwitness struck |",
               "|---|---|---|---|---|---|"]
        for a in aside:
            md.append(f"| {a['key']} | {a['at']} | {a['whisper']} | {a['verdict']} | {a['why']} | {a['struck'] or '-'} |")
        md.append("")

    md += ["## Real words Earwitness flagged", ""]
    n = len(false_flags)
    if n:
        fill = sum(1 for f in false_flags if norm(f["word"]) in FILLERS)
        short = sum(1 for f in false_flags if norm(f["word"]) not in FILLERS and len(norm(f["word"])) <= 3)
        skipped = sum(1 for f in false_flags if f["support"] == 0)
        ov = sum(1 for f in false_flags if f["overlap"])
        md += [f"{n} flags on words the reference confirms. {fill} are fillers (uh, um, oh), "
               f"{short} more are words of 3 letters or fewer, {n - fill - short} are longer. "
               f"{skipped} were skipped outright by the aligner, the rest were placed on audio "
               f"with weak letter support and little voice. {ov} fall while both people are talking.", ""]
        common = Counter(norm(f["word"]) for f in false_flags).most_common(20)
        md += ["Most flagged real words: " + ", ".join(f"{w} ({c})" for w, c in common) + ".", ""]
        md += ["Longer real words flagged (first 40):", ""]
        longer = [f for f in false_flags if len(norm(f["word"])) > 3 and norm(f["word"]) not in FILLERS]
        md += ["| consultation | model | at | word | support | voice | overlap |", "|---|---|---|---|---:|---:|---|"]
        for f in longer[:40]:
            md.append(f"| {f['name'].replace('_consultation', ' c')} | {f['model']} | "
                      f"{mmss(f['start'] or 0)} | {f['word']} | {f['support']} | {f['speech']} | "
                      f"{'yes' if f['overlap'] else ''} |")
    floor = OUT / "floor.json"
    if floor.exists():
        fl = json.loads(floor.read_text())
        w = sum(v["words"] for v in fl.values())
        st = sum(v["struck"] for v in fl.values())
        most = Counter()
        for v in fl.values():
            most.update(dict(v["most"]))
        md += ["", "### The same detector on the human transcript", "",
               f"`real_calls.py floor` checks the reference itself, one utterance at a time against "
               f"its own stretch of audio, on the first {len(fl)} consultations. Every word there was "
               f"said, and no Whisper output or labeling is involved: Earwitness still strikes "
               f"**{st} of {w} words ({st / max(1, w):.1%})**, most often "
               + ", ".join(f"{k} ({c})" for k, c in most.most_common(10)) + ". (floor.json was "
               "measured before `settle()`; rerun `real_calls.py floor` for the current number.)", ""]
        summary["floor"] = {"consultations": len(fl), "words": w, "struck": st}
    summary["false_flags"] = false_flags
    tag = os.environ.get("EARWITNESS_SECOND_TAG", "")
    tail = "-second-opinion" + tag.replace("_", "-") if SECOND else ""
    if SECOND:
        who = ("NVIDIA's FastConformer CTC (the small model the FRONTIER demo runs)" if tag == "_ctc"
               else "NVIDIA's Parakeet TDT 0.6B")
        md[0] += " (with the second opinion)"
        md.insert(2, "Same as REPORT.md, plus the optional second opinion from `earwitness/crosscheck.py`, "
                     f"here {who}: every whole sentence Whisper wrote twice or more in a row is played to it, "
                     "and copies it doesn't hear are struck; around every struck run it listens again, and "
                     "words it plainly hears in place are unstruck. Run `eval/crosscheck_calls.py`, then "
                     "`real_calls.py report --second-opinion` (set EARWITNESS_PARAKEET and "
                     "EARWITNESS_SECOND_TAG=_ctc for the small model).\n")
    (OUT / f"summary{tail}.json").write_text(json.dumps(summary, indent=1))
    (OUT / f"REPORT{tail}.md").write_text("\n".join(md) + "\n")
