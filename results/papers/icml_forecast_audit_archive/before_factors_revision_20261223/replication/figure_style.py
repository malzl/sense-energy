"""One visual vocabulary for all figures of the paper.

Every figure is drawn at the width at which LaTeX prints it, so that the type sizes below are the printed sizes.
Text uses two sizes (8 pt for labels and headings, 7.5 pt for ticks, legends and cell values) and one colour.
Explanations belong in the captions: the plots carry data, axes, legends, facet names and panel letters only.
"""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Printed widths in inches: \textwidth of the ICML template, and the fractions used in supplements.tex.
TEXT_WIDTH = 6.75
WIDTHS = {"sites": 0.93 * TEXT_WIDTH, "score_reuse": 0.94 * TEXT_WIDTH, "distance": 0.56 * TEXT_WIDTH,
          "readout": 0.56 * TEXT_WIDTH}

LABEL = 8.0
SMALL = 7.5
INK = "#1A1A1A"
GREY = "#7A7A7A"
LIGHT = "#B8B8B8"
FAINT = "#E6E6E6"

# Okabe-Ito colours. Forecast origins keep their colour in every figure.
EARLY = "#D55E00"  # 16:30
MIDNIGHT = "#0072B2"  # midnight
# The key of Figures 4 and 9 (and the Chronos-Bolt issue-time comparison wherever it reappears).
BOLT_TIME = "#0072B2"
BOLT_HISTORY = "#009E73"
C2_RATE6 = "#CC79A7"
C2_RATE5 = "#E69F00"
LORA = INK

# Evaluation sets and training schedules in Figures 1 to 4 and their appendix companions.
TRAIN_RECORDS = EARLY  # targets used to fine-tune the evaluated model
WITHHELD = INK  # the same targets in fits that held them out
LATER = GREY  # dates after all training
VARIED = "#009E73"  # training at several origins
MODEL_COLOURS = {"bolt": INK, "c2": "#CC79A7"}  # Chronos-Bolt Tiny, Chronos-2
# Tick positions (readings added after 16:30) and their clock times.
READING_TICKS = [0, 3, 6, 9, 12, 15]
READING_TIMES = ["16:30", "18:00", "19:30", "21:00", "22:30", "00:00"]

KEY = [
    ("bolt_time", "Chronos-Bolt Tiny, issue time", BOLT_TIME, "o"),
    ("bolt_history", "Chronos-Bolt Tiny, history length", BOLT_HISTORY, "s"),
    ("c2_rate6", "Chronos-2, issue time, rate $10^{-6}$", C2_RATE6, "D"),
    ("c2_rate5", "Chronos-2, issue time, rate $10^{-5}$", C2_RATE5, "^"),
]
LORA_KEY = ("lora", "Chronos-2, low-rank adaptation", LORA, "X")
# Marker areas for passes 1, 2, 4, 8 and 16: later passes are larger.
PASS_SIZES = [7, 10, 14, 20, 34]

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "TeX Gyre Heros", "DejaVu Sans"],
    "font.size": LABEL,
    "font.weight": "normal",
    "axes.titleweight": "normal",
    "axes.labelweight": "normal",
    "axes.labelsize": LABEL,
    "axes.titlesize": LABEL,
    "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL,
    "legend.fontsize": SMALL,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.4,
    "legend.borderaxespad": 0.2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelpad": 3,
    "mathtext.default": "regular",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "mathtext.cal": "Liberation Sans",
    "mathtext.sf": "Liberation Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}
mpl.rcParams.update(STYLE)
PDF_META = {"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}


def figure(width, height, **kw):
    """A figure at its printed size, laid out by matplotlib's constrained layout."""
    return plt.figure(figsize=(width, height), layout="constrained", **kw)


def panel(ax, letter, heading=""):
    """Panel letter (the only bold text) and a plain heading, left-aligned above the axes."""
    ax.set_title("")
    ax.text(0, 1.04, letter, transform=ax.transAxes, fontsize=LABEL, fontweight="bold", ha="left",
            va="bottom")
    if heading:
        ax.text(0.075 if len(letter) else 0, 1.04, heading, transform=ax.transAxes, fontsize=LABEL,
                ha="left", va="bottom")


def heading(ax, letter, text, pad=4):
    """Panel letter and heading as an axes title (keeps constrained layout aware of the text)."""
    ax.set_title(r"$\mathbf{" + letter + r"}$" + "   " + text if letter else text, loc="left", pad=pad,
                 fontsize=LABEL)


def reference(ax, value=0, axis="y", **kw):
    style = dict(color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    style.update(kw)
    return (ax.axhline if axis == "y" else ax.axvline)(value, **style)


def zero(ax, axis="y"):
    return (ax.axhline if axis == "y" else ax.axvline)(0, color=LIGHT, lw=0.6, zorder=0.5)


def key_handles(entries, size=5.0):
    """Legend handles for (name, label, colour, marker) entries; filled markers without a halo."""
    return [Line2D([], [], marker=m, ms=size + (1 if m == "X" else 0), lw=0, color=c, mec=c, label=lab)
            for _, lab, c, m in entries]


def save(fig, folder, key):
    fig.savefig(folder / (key + ".pdf"), metadata=PDF_META)
    plt.close(fig)
