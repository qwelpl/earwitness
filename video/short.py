"""The 3 minute cut: trims the parts record.mjs made in out/ and stitches them with the score.

Run after `node video/record.mjs scenes clips`. Writes out/earwitness-demo-3min.mp4.
`python3 video/short.py name.mp4 hook` opens on the cold open instead; `models` also adds the other speech models.
"""
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "out"
DEST = OUT / (sys.argv[1] if len(sys.argv) > 1 else "earwitness-demo-3min.mp4")
X, MUSIC_GAIN = 0.4, 0.7

# (part, in, out) in seconds of each part's own file
CUTS = [("intro", 0, 22.6), ("problem", 7.8, 53.5), ("landscape", 0, 21.0), ("check", 7.0, 45.5),
        ("versus", 0.8, 14.5), ("results", 0, 28.5), ("end", 0, 11.0)]
# opens on the struck dose so the point lands in the first 10 seconds
HOOK = [("cold", 0.6, 12.6), ("intro", 0, 21.0), ("problem", 7.8, 53.5), ("landscape", 0, 15.5),
        ("check", 7.0, 44.5), ("versus", 0.8, 13.0), ("results", 0, 26.5), ("end", 0, 11.0)]
# hook cut plus the other speech models
MODELS = [("cold", 2.5, 12.6), ("intro", 1.0, 25.5), ("problem", 9.5, 54.5), ("landscape", 0.5, 17.0),
          ("check", 11.0, 23.2), ("check", 32.3, 48.3), ("versus", 0.8, 16.0), ("results", 0, 25.0), ("models", 0, 8.8), ("end", 0, 9.4)]
# models cut plus the real consultations, for FRONTIER
FRONTIER = [("cold", 3.5, 12.6), ("intro", 1.0, 22.0), ("problem", 11.0, 52.5), ("landscape", 0.5, 15.5),
            ("check", 11.0, 23.2), ("check", 32.3, 48.3), ("versus", 0.8, 15.0), ("results", 0, 22.0),
            ("models", 0, 8.6), ("clinic", 0, 13.0), ("end", 0, 9.0)]
# frontier cut with the dose check and the newer results
FRONTIER2 = [("cold", 3.5, 12.6), ("intro", 1.0, 19.5), ("problem", 11.0, 52.5), ("landscape", 0.5, 13.0),
             ("check", 5.8, 18.0), ("check", 24.5, 40.5), ("dose", 1.5, 15.2), ("versus", 0.8, 15.0),
             ("results", 0, 22.0), ("clinic", 0, 15.8), ("end", 0, 8.6)]
# same cut, end card shortened so it stays under a 3 minute limit (GenHacks); every earlier moment is unchanged
# slower stats, no "why not solved" slide, so every number can be read
FRONTIER3 = [("cold", 3.5, 12.6), ("intro", 1.0, 23.5), ("problem", 11.0, 52.5), ("check", 5.8, 18.0),
             ("check", 24.5, 40.5), ("dose", 1.5, 15.2), ("versus", 0.8, 17.0), ("results", 0, 23.5),
             ("clinic", 0, 18.4), ("end", 0, 8.6)]
GENHACKS = FRONTIER2[:-1] + [("end", 2.0, 8.6)]
if len(sys.argv) > 2:
    CUTS = {"hook": HOOK, "models": MODELS, "frontier": FRONTIER, "frontier2": FRONTIER2, "genhacks": GENHACKS, "frontier3": FRONTIER3}[sys.argv[2]]


def probe(f):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)])
    return float(out)


info = json.loads((OUT / "clips.json").read_text())
parts = []
for name, a, b in CUTS:
    b = min(b, probe(OUT / f"{name}.mp4"))
    parts.append({"name": name, "file": OUT / f"{name}.mp4", "in": a, "dur": b - a})

args = ["ffmpeg", "-y", "-loglevel", "error"]
for p in parts:
    args += ["-ss", f"{p['in']:.3f}", "-t", f"{p['dur']:.3f}", "-i", str(p["file"])]
filt = "".join(f"[{i}:v]setsar=1,format=yuv420p[n{i}];" for i in range(len(parts)))
prev, at, starts = "[n0]", parts[0]["dur"], [0.0]
for i in range(1, len(parts)):
    off = at - X
    starts.append(off)
    label = "[v]" if i == len(parts) - 1 else f"[x{i}]"
    filt += f"{prev}[n{i}]xfade=transition=fade:duration={X}:offset={off:.3f}{label};"
    prev, at = label, off + parts[i]["dur"]
total = at

# the app's own audio, kept only where it falls inside the trimmed part
segs = []
for i, p in enumerate(parts):
    for a in info[p["name"]].get("audio", []):
        at = a["at"] - p["in"]
        if a["dur"] < 0.05 or at < 0 or at + a["dur"] > p["dur"]:
            continue
        name = urllib.parse.unquote(a["src"].split("?")[0].split("#")[0].split("/")[-1])
        segs.append({"file": str(ROOT / "samples" / name), "from": a["from"], "dur": a["dur"], "at": starts[i] + at})

timing = [{"part": p["name"], "start": round(starts[i], 2), "end": round(starts[i] + p["dur"], 2),
           "stretch": info[p["name"]].get("stretch") or 1} for i, p in enumerate(parts)]
(OUT / "timing.json").write_text(json.dumps(timing, indent=2))
(OUT / "segs.json").write_text(json.dumps(segs, indent=2))
subprocess.run([sys.executable, str(HERE / "music.py")], check=True)

n = len(parts)
for s in segs:
    args += ["-i", s["file"]]
args += ["-i", str(OUT / "music.wav")]
music = n + len(segs)
for j, s in enumerate(segs):
    ms = round(s["at"] * 1000)
    filt += (f"[{n + j}:a]atrim=start={s['from']:.3f}:duration={s['dur']:.3f},asetpts=PTS-STARTPTS,"
             f"aresample=48000,afade=t=in:d=0.05,afade=t=out:st={max(0, s['dur'] - 0.08):.3f}:d=0.08,adelay={ms}|{ms}[a{j}];")
filt += "".join(f"[a{j}]" for j in range(len(segs)))
filt += f"amix=inputs={len(segs)}:normalize=0,apad,atrim=0:{total:.3f},volume=1.6,aformat=channel_layouts=stereo[app];"
filt += f"[{music}:a]volume={MUSIC_GAIN}[m];[app][m]amix=inputs=2:normalize=0,alimiter=limit=0.89:level=false[a]"
args += ["-filter_complex", filt, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "19",
         "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(DEST)]
subprocess.run(args, check=True)
for t in timing:
    print(f"{t['part']:11} {t['start']:6.1f} - {t['end']:.1f}")
print("audio clips", len(segs), "total", round(probe(DEST), 2), "s ->", DEST)
