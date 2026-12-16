"""Shared figure style: fonts, sizes, colours and small helpers.

Colours (checked for colour-vision deficiency with an all-pairs CVD test):
  hyperbolic  #4459c9  indigo
  Waxman      #b5338a  magenta
  empirical   #e0622a  orange
  null models greys, always with a second cue (marker shape or line style)
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
# Folders can be redirected (e.g. to test figures against another set of results).
FIGURES = Path(os.environ.get("NETGEOM_FIGURES", ROOT / "2.0 Figures"))

INK = "#1d1d1f"
INK2 = "#5f6368"
RULE = "#d9dce1"
COLORS = {
    "hyperbolic": "#4459c9",
    "waxman": "#b5338a",
    "empirical": "#e0622a",
    "er": "#9aa0a8",
    "dp": "#4a4f57",
    "shuffle": "#c4c8ce",
}
MARKERS = {"hyperbolic": "o", "waxman": "D", "empirical": "s", "er": "^", "dp": "v"}
NAMES = {"hyperbolic": "Hyperbolic", "waxman": "Waxman", "er": "Erdős–Rényi", "dp": "Degree-preserving",
         "citation": "Citation", "email": "E-mail", "twitch": "Twitch"}
DIVERGING = mpl.colors.LinearSegmentedColormap.from_list("cg_div", ["#3b54c4", "#f3f3f3", "#c8462a"])
SEQUENTIAL = mpl.colors.LinearSegmentedColormap.from_list("cg_seq", ["#ffffff", "#c9cdf0", "#4459c9", "#1c2a6b"])

MM = 1 / 25.4
SINGLE = 89 * MM      # Nature single column
DOUBLE = 183 * MM     # Nature double column


def apply() -> None:
    mpl.rcParams.update({
        "svg.hashsalt": "netgeom",          # fixed ids, so SVG files are identical between runs
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold",
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlepad": 6,
        "legend.frameon": False, "legend.handlelength": 1.4,
        "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    })


def title(ax, text: str, letter: str | None = None) -> None:
    """Left-aligned panel title; in assembled figures the bold panel letter sits just left of it."""
    t = ax.set_title(text, loc="left")
    if letter:
        ax.annotate(letter, xy=(0, 0), xycoords=t, xytext=(-5, 0), textcoords="offset points",
                    ha="right", va="bottom", fontweight="bold", fontsize=8)


def letter_at(ax, x: float, y: float, letter: str | None) -> None:
    """Bold panel letter at axes coordinates (x, y), for panels made of several small axes."""
    if letter:
        ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom", ha="left")


def save(fig, path_stem: Path) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        meta = {"svg": {"Date": None}, "pdf": {"CreationDate": None}, "png": None}[ext]   # no timestamps: identical reruns give identical files
        fig.savefig(path_stem.with_suffix(f".{ext}"), metadata=meta)
    plt.close(fig)
