"""One example and aggregate diagnostics for forecasts made separately by band.

Panel a draws each possible span (probability one half within its band) as an interval bar on
one grid of periods. Period 4 is shaded down both bands, and the span that contains it is orange.
Panel b gives the mean over three fits as a point and their range as a bar without caps; the
paired intervals of Figure 4 have caps. Nested forecasts are zero by construction (caption).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import LABEL, TICK, WIDTH, blue, gray, grid, letter, light, orange, save, src
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

SPANS = [  # band, first period, last period, vertical position
    ("First band", 2, 2, 0.0),
    ("First band", 4, 4, 1.0),
    ("Second band", 1, 2, 2.55),
    ("Second band", 2, 3, 3.55),
]
SERIES = [("alone", "Separate spans", orange, "s", 0.15), ("mix", "With history", blue, "o", -0.15)]
EXPECTED = {
    "alone": [7.1, 4.9, 41.9],
    "mix": [3.1, 2.3, 21.6],
}


def example(f):
    ax = f.add_axes([0.02, 0.06, 0.38, 0.8])
    ax.set(xlim=(-1.55, 4.7), ylim=(4.25, -1.2))
    ax.axis("off")
    # period 4 is the one reading that only the first band can place inside a span
    ax.add_patch(Rectangle((3.5, -0.62), 1.0, 4.55, fc="#F6E3D9", ec="none", zorder=0))
    for p in range(1, 5):
        ax.text(p, -0.85, str(p), ha="center", va="center", size=TICK)
    ax.text(0.45, -0.85, "Period", ha="right", va="center", size=TICK)
    for band, first, last, y in SPANS:
        for p in range(1, 5):
            ax.add_patch(Rectangle((p - 0.46, y - 0.31), 0.92, 0.62, fc=light, ec="none",
                                   zorder=1, alpha=0.85))
        c = orange if first <= 4 <= last else blue
        ax.add_patch(Rectangle((first - 0.46, y - 0.2), last - first + 0.92, 0.4, fc=c,
                               ec="none", zorder=2))
    for band, y in (("First band", 0.5), ("Second band", 3.05)):
        ax.text(0.45, y, band, ha="right", va="center", size=LABEL)
    for band, first, last, _y in SPANS:  # the drawing must follow the example in the text
        assert (band == "First band") == ((first, last) in [(2, 2), (4, 4)])
    assert not any(first <= 4 <= last for band, first, last, _ in SPANS if band == "Second band")


def rates(f):
    bx = f.add_axes([0.655, 0.3, 0.315, 0.56])
    bx.set(ylim=(-0.5, 2.5), xlim=(-1, 52), xticks=[0, 10, 20, 30, 40, 50])
    bx.set_yticks([2, 1, 0], ["Clinical sites", "Electricity clients", "Database instances"])
    bx.set_xlabel("Days with incompatible forecasts (%)")
    bx.set_axisbelow(True)
    for y in range(3):
        bx.axhline(y, color=grid, lw=0.5, zorder=0)
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.axvline(0, color=gray, lw=0.8, zorder=1)
    for i, d in enumerate(["nhs", "electricity", "redset"]):
        data = pd.read_csv(src / (d + "_compatibility.csv"))
        nested = data[data.model == "nested"].over1.to_numpy()
        assert len(nested) == 6 and (nested == 0).all()
        for tag, _label, col, shape, dy in SERIES:
            v = data[(data.model == "separate") & (data.variant == tag)].over1.to_numpy()
            assert len(v) == 3 and round(v.mean(), 1) == EXPECTED[tag][i]
            y = 2 - i + dy
            bx.plot([v.min(), v.max()], [y, y], lw=1.6, color=col, solid_capstyle="butt",
                    alpha=0.55, zorder=2)
            bx.plot(v.mean(), y, marker=shape, color=col, ms=3.8, ls="none", zorder=3)
    handles = [
        Line2D([], [], marker=shape, color=col, ms=3.8, ls="none")
        for _tag, _label, col, shape, _dy in SERIES
    ] + [Line2D([], [], color=gray, lw=1.6, alpha=0.55, solid_capstyle="butt")]
    labels = [label for _t, label, _c, _s, _d in SERIES] + ["Range across three fits"]
    bx.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.32, 1.02), ncol=3,
              handlelength=1.3, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)


def draw():
    f = plt.figure(figsize=(WIDTH, 2.0))
    letter(f, 0.003, 0.985, "a")
    letter(f, 0.47, 0.985, "b")
    example(f)
    rates(f)
    save(f, "compatibility")


if __name__ == "__main__":
    draw()
