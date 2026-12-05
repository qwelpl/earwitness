import argparse

from .check import check

p = argparse.ArgumentParser(prog="earwitness", description="flag transcript words the audio doesn't back up")
p.add_argument("audio")
p.add_argument("-t", "--transcript", help="transcript text or @file; default runs whisper")
p.add_argument("-m", "--model", default="base.en")
args = p.parse_args()

text = args.transcript
if text and text.startswith("@"):
    text = open(text[1:]).read()

r = check(args.audio, text, args.model)
marks = {"heard": "", "doubtful": "?", "unheard": "!!", "unscored": "~"}
print(f"[{r['source']}] {r['duration']}s  timings {r['timings']}")
print(" ".join(w["word"] + marks[w["verdict"]] for w in r["words"]))
for c in r["claims"]:
    tag = "UNHEARD " if c["unheard"] else "doubtful"
    print(f"  {tag} {c['start']}-{c['end']}s speech={c['speech']:.2f}  \"{c['text']}\"")
print("acoustic model heard:", r["heard_all"])
