"""Typography for the hospital forecasting manuscript at its 180 mm artwork width."""

import matplotlib as mpl

TEXT = 8
INK = "#26332E"


def configure():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Lato", "DejaVu Sans"],
            "font.size": TEXT,
            "font.weight": "normal",
            "text.color": INK,
            "axes.labelsize": TEXT,
            "axes.labelcolor": INK,
            "axes.labelweight": "normal",
            "axes.titlesize": TEXT,
            "axes.titleweight": "normal",
            "axes.edgecolor": "#68736D",
            "axes.linewidth": 0.55,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": TEXT,
            "ytick.labelsize": TEXT,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": TEXT,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def panel(fig, x, y, letter, name=None):
    """Keep the panel reference and its name on a single line of ordinary text."""
    label = f"({letter})"
    if name:
        label += f"  {name}"
    fig.text(x, y, label, fontsize=TEXT, va="baseline", color=INK)
