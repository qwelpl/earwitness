"""A second, smaller set: Fareez et al. 2022, "A dataset of simulated
patient-physician medical interviews with a focus on respiratory cases"
(Scientific Data 9:313, CC0, figshare article 16550013). OSCE-style interviews
by Canadian medical students and residents, one mixed mp3 per interview and a
hand-cleaned transcript with no timings.

The whole set is one 1 GB zip. `fetch` reads only the members it needs over HTTP
range requests, so only SAMPLE gets downloaded. Without timings, the
"reordered" labeling rule uses positions in the transcript instead of seconds.
"""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = "https://ndownloader.figshare.com/files/30598530"

# a fixed spread over the case types, first few of each
SAMPLE = (["CAR0001", "CAR0002", "CAR0003", "CAR0004", "DER0001", "GAS0001", "GAS0002",
           "GAS0003", "GAS0004", "GEN0001", "MSK0001", "MSK0002", "MSK0003", "MSK0004",
           "RES0001", "RES0002", "RES0003", "RES0004", "RES0005", "RES0006"])


class Remote(io.RawIOBase):
    """A read-only file over HTTP range requests. figshare hands out a fresh
    short-lived S3 link on every request, so each read goes through it again."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.size, self.pos + len(buf)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


class Fareez:
    out = ROOT / "eval" / "fareez"
    default = "~/Downloads/fareez-sample"

    @staticmethod
    def names(folder):
        return [n for n in SAMPLE if (folder / f"{n}.txt").exists()]

    @staticmethod
    def audio(folder, name):
        return folder / f"{name}.mp3"

    @staticmethod
    def fetch(folder):
        folder.mkdir(parents=True, exist_ok=True)
        z = zipfile.ZipFile(io.BufferedReader(Remote(ZIP), 1 << 20))
        for name in SAMPLE:
            for member, ext in ((f"Data/Audio Recordings/{name}.mp3", "mp3"),
                                (f"Data/Clean Transcripts/{name}.txt", "txt")):
                dst = folder / f"{name}.{ext}"
                if dst.exists():
                    continue
                with z.open(member) as src:  # zipfile checks the CRC as it reads
                    data = src.read()
                dst.write_bytes(data)
            print("got", name, flush=True)

    @staticmethod
    def reference(folder, name):
        turns = []
        for line in (folder / f"{name}.txt").read_text(errors="replace").splitlines():
            m = re.match(r"\s*([DP])\s*:\s*(.*)", line)
            if m and m.group(2).strip():
                text = re.sub(r"\s+", " ", m.group(2)).strip()
                turns.append({"start": None, "end": None, "who": "doctor" if m.group(1) == "D" else "patient",
                              "raw": text, "text": text})
        return turns
