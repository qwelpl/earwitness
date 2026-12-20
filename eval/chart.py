"""Results figure for the README, built from the ablation tables in eval/RESULTS.md.

    python eval/chart.py    -> docs/results-chart.png
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results-chart.png"

CREAM = "#f6f5f1"
INK = "#1b1a18"
MUTED = "#6b6862"
RED = "#c0331f"
GREYS = ["#a9a59c", "#cfcbc2"]

METHODS = [
    ("whisper_vad", "Whisper timestamps\n+ voice check"),
    ("forced", "Standard forced\nalignment"),
    ("full", "Earwitness"),
]


def tables(md):
    """Each '| method | ...' table in the file, as {method: [cells]}."""
    found = []
    for block in re.split(r"\n\s*\n", md):
        lines = [l for l in block.splitlines() if l.startswith("|")]
        if not lines or not lines[0].startswith("| method"):
            continue
        rows = {}
        for line in lines[2:]:
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[0]] = cells[1:]
        found.append(rows)
    return found


def frac(cell):
    a, b = re.match(r"(\d+)/(\d+)", cell).groups()
    return int(a), int(b)


def pct(cell):
    return float(re.search(r"\(([\d.]+)%\)", cell).group(1))


def load():
    held, libri = tables((ROOT / "eval" / "RESULTS.md").read_text())[:2]
    caught = {m: frac(held[m][0]) for m, _ in METHODS}
    wrong = {m: (int(held[m][2].split()[0]), pct(held[m][2])) for m, _ in METHODS}
    cont = {m: frac(libri[m][0]) for m, _ in METHODS if m in libri}
    return caught, wrong, cont


def fonts():
    fdir = ROOT / "web" / "fonts"
    if (fdir / "SourceSerif4-var.ttf").exists():
        font_manager.fontManager.addfont(str(fdir / "SourceSerif4-var.ttf"))
    names = {f.name for f in font_manager.fontManager.ttflist}
    serif = "Source Serif 4" if "Source Serif 4" in names else "DejaVu Serif"
    # the variable Public Sans only loads its thinnest weight here, so use a system sans
    sans = next((n for n in ("Helvetica Neue", "Helvetica", "Arial") if n in names), "DejaVu Sans")
    return serif, sans


def panel(ax, title, sub, values, labels, xmax, serif):
    ys = range(len(METHODS))[::-1]
    for y, (m, _) in zip(ys, METHODS):
        colour = RED if m == "full" else GREYS[0] if m == "whisper_vad" else GREYS[1]
        if m not in values:
            ax.text(xmax * 0.02, y, "not run on this set", va="center", fontsize=10, color=MUTED, style="italic")
            continue
        ax.barh(y, values[m], height=0.62, color=colour)
        ax.text(values[m] + xmax * 0.02, y, labels[m], va="center", fontsize=11.5,
                color=RED if m == "full" else INK, weight="bold" if m == "full" else "normal")
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(METHODS) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.axvline(0, color=INK, lw=1)
    ax.set_title(title, loc="left", family=serif, fontsize=15, color=INK, pad=24)
    ax.text(0, 1.04, sub, transform=ax.transAxes, fontsize=10, color=MUTED)


def main():
    caught, wrong, cont = load()
    serif, sans = fonts()
    plt.rcParams.update({"font.family": sans, "text.color": INK, "figure.facecolor": CREAM,
                         "axes.facecolor": CREAM, "savefig.facecolor": CREAM})

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"wspace": 0.35})
    fig.subplots_adjust(left=0.13, right=0.97, top=0.74, bottom=0.1)

    rate = {m: 100 * a / b for m, (a, b) in caught.items()}
    panel(axes[0], "Hallucinated words caught", "held-out clips, real Whisper output",
          rate, {m: f"{a}/{b}  ({rate[m]:.0f}%)" for m, (a, b) in caught.items()}, 130, serif)

    flagged = {m: p for m, (_, p) in wrong.items()}
    panel(axes[1], "Real words wrongly flagged", "same clips, lower is better",
          flagged, {m: f"{n}  ({p:.1f}%)" for m, (n, p) in wrong.items()}, 6.2, serif)

    rate = {m: 100 * a / b for m, (a, b) in cont.items()}
    panel(axes[2], "Made-up words caught", "continuous LibriSpeech, sentence spliced in",
          rate, {m: f"{rate[m]:.0f}%" for m in cont}, 125, serif)

    for y, (_, label) in zip(range(len(METHODS))[::-1], METHODS):
        axes[0].text(-0.04, y, label, transform=axes[0].get_yaxis_transform(), ha="right",
                     va="center", fontsize=11, color=RED if label == "Earwitness" else INK,
                     weight="bold" if label == "Earwitness" else "normal")

    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
