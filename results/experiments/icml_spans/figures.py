"""Vector figures. Only synthetic values, aggregate results and public sources.

House rules for all six figures (redesign of 2026-12-15):
- the plot shows data, axes with units, a plain legend and facet names; explanations go in the
  LaTeX caption, never into the plot (no notes, arrows, callouts, brackets or value labels);
- one text size for labels, one for ticks and legends; all text in ink, none in series colours;
  bold only for the panel letters;
- colour always comes with a second cue (line style, marker or position), so greyscale works;
- plain markers without halos.
"""

from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parent
src = root / "summaries"
output = root / "plots"
output.mkdir(exist_ok=True)
ink = "#142D3B"
blue = "#156EAC"
teal = "#087F79"
orange = "#B5491F"
gray = "#596776"
grid = "#D7DFE3"
light = "#EEF2F5"  # lowest value or no outcome
mid = "#9CBFD9"  # intermediate value or partial outcome
WIDTH = 6.75  # text width of the ICML template, inches
LABEL, TICK = 8.0, 7.5  # the only two text sizes besides the panel letters
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Liberation Sans", "DejaVu Sans"],
        "pdf.use14corefonts": True,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.linewidth": 0.6,
        "axes.edgecolor": gray,
        "axes.labelcolor": ink,
        "axes.labelsize": LABEL,
        "axes.titlesize": LABEL,
        "font.size": LABEL,
        "text.color": ink,
        "ytick.color": ink,
        "xtick.color": ink,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": TICK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.6,
        "legend.frameon": False,
        "legend.handlelength": 2.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.2,
        "axes.unicode_minus": False,
        "savefig.dpi": 480,
        "pdf.compression": 6,
    }
)
DASH = {"solid": "-", "dashed": (0, (4.2, 1.8)), "dotted": (0, (1.1, 1.5))}
# The core Helvetica font has no minus glyph; an en dash has the same width and height.
signed = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "–"))


def save(f, name):
    f.savefig(output / (name + ".pdf"), metadata={"CreationDate": None, "Creator": "Matplotlib"})
    f.savefig(output / (name + ".png"), dpi=320)
    plt.close(f)


def letter(f, x, y, label):
    f.text(x, y, label, fontweight="bold", size=10, va="top", ha="left")


BANDS = [(1, blue, DASH["solid"], "o"), (2, teal, DASH["dashed"], "s"), (4, orange, DASH["dotted"], "^")]
BAND_LABELS = ["0–5%", "5–10%", "15–20%"]
PROFILE = np.array(
    [72, 76, 80, 82, 85, 87, 89, 95, 100, 98, 93, 88, 84, 86, 96, 88, 84, 85, 88, 87, 84, 81, 76]
)
TARGETS = [(3, blue, DASH["dotted"]), (10, orange, DASH["dashed"])]


def example_panel(f):
    """Panel a: one profile, two cuts, the readings above each threshold and the shortest window."""
    t = np.arange(12, 35) / 2  # start of each half-hour, 06:00 to 17:00
    y = PROFILE
    hits = {m: y > 100 - m for m in (3, 10)}  # strict threshold, as in example.csv
    windows = {m: (t[hits[m]].min(), t[hits[m]].max() + 0.5) for m in (3, 10)}
    assert windows == {3: (10.0, 11.0), 10: (9.5, 13.5)} and y.max() == 100
    assert y[t == 13.0][0] == 96 and hits[3].sum() == 2 and (hits[3] <= hits[10]).all()
    pd.DataFrame(
        {"hour": t, "power": y, "inside_3": hits[3].astype(int), "inside_10": hits[10].astype(int)}
    ).to_csv(src / "example.csv", index=False)

    left, width = 0.083, 0.37
    ax = f.add_axes([left, 0.43, width, 0.52])
    ax.step(np.r_[t, 17.5], np.r_[y, y[-1]], where="post", color=ink, lw=1.3, zorder=3)
    ax.set(xlim=(6, 17.5), ylim=(70, 103), yticks=[70, 80, 90, 100], ylabel="Demand (kW)")
    ax.set_xticks(np.arange(6, 18, 2), [])
    handles = []
    for margin, c, ls in TARGETS:
        level = 100 - margin
        ax.hlines(level, 6, 17.5, color=c, ls=ls, lw=0.9, zorder=2)
        handles.append(Line2D([], [], color=c, ls=ls, lw=0.9))
    ax.legend(handles, ["97 kW, cut of 3 kW", "90 kW, cut of 10 kW"], loc="lower right",
              bbox_to_anchor=(0.9, 0.0), handlelength=2.6)

    rows = f.add_axes([left, 0.175, width, 0.2])
    rows.set(xlim=(6, 17.5), ylim=(0, 2))
    for side in ("left", "top", "right", "bottom"):
        rows.spines[side].set_visible(False)
    ticks = np.arange(6, 18, 2)
    rows.set_xticks(ticks, [f"{n:02d}:00" for n in ticks])
    rows.tick_params(axis="x", length=0, pad=2)
    rows.set_yticks([1.5, 0.5], ["3 kW", "10 kW"])
    rows.tick_params(axis="y", length=0)
    for k, (margin, c, _ls) in enumerate(TARGETS):
        yc = 1.5 - k
        for start in t[hits[margin]]:
            rows.add_patch(Rectangle((start + 0.045, yc - 0.27), 0.41, 0.54, fc=c, ec="none"))
        lo, hi = windows[margin]
        rows.add_patch(
            Rectangle((lo - 0.06, yc - 0.4), hi - lo + 0.12, 0.8, fc="none", ec=c, lw=1.0)
        )


def population_panel(f):
    """Panel b: two populations that agree on every local law but prefer different windows."""
    worlds = []
    for parity in [0, 1]:
        worlds.append(
            np.array(
                [
                    [90 + 9 * i, 90 + 9 * j, 100, 99 - 9 * j, 90 + 9 * k]
                    for i, j, k in product([0, 1], repeat=3)
                    if (i + j + k) % 2 == parity
                ]
            )
        )
    pd.DataFrame(np.vstack(worlds), columns=["t" + str(j + 1) for j in range(5)]).assign(
        population=np.repeat(["A", "B"], 4)
    ).to_csv(src / "populations.csv", index=False)

    def expected(yy, start):
        reduced = yy.copy()
        reduced[:, start : start + 2] -= 10
        return 100 - reduced.max(1).mean()

    value = {(p, s): expected(worlds[p], s) for p in (0, 1) for s in (1, 2)}
    assert np.allclose([value[0, 1], value[0, 2], value[1, 1], value[1, 2]], [1, 3.25, 3.25, 1])
    assert all((w[:, 2] == 100).all() and (w.max(1) == 100).all() for w in worlds)

    x_left, x_width, x_span = 0.525, 0.47, 12.2
    ax = f.add_axes([x_left, 0.39, x_width, 0.58])
    ax.set(xlim=(0, x_span), ylim=(3.6, -1.75))
    ax.axis("off")
    shade = {90: (light, ink), 99: (mid, ink), 100: (ink, "white")}
    origin = (1.45, 7.15)  # x position of the first column of A and B
    for p, x0 in enumerate(origin):
        yy = worlds[p]
        ax.text(x0 + 2, -1.45, "Population " + "AB"[p], ha="center", va="center", size=LABEL)
        for col in range(5):
            ax.text(x0 + col, -0.78, str(col + 1), ha="center", va="center", size=TICK)
            for row in range(4):
                bg, fg = shade[yy[row, col]]
                ax.add_patch(
                    Rectangle((x0 + col - 0.46, row - 0.44), 0.92, 0.88, fc=bg, ec="none")
                )
                ax.text(x0 + col, row, str(yy[row, col]), ha="center", va="center", size=TICK,
                        color=fg)
        best = 2 if value[p, 2] > value[p, 1] else 1  # first column of the preferred window
        ax.add_patch(
            Rectangle((x0 + best - 0.56, -0.56), 2.12, 4.12, fc="none", ec=orange, lw=1.5,
                      joinstyle="miter")
        )
        # expected reduction of the two central windows, on one scale for both populations
        fx = x_left + x_width * (x0 - 0.46) / x_span
        bx = f.add_axes([fx, 0.15, x_width * 4.92 / x_span, 0.14])
        bars = [value[p, 1], value[p, 2]]
        bx.barh([1, 0], bars, height=0.62,
                color=[orange if s == best else "#C5D0D8" for s in (1, 2)])
        bx.set(xlim=(0, 3.5), ylim=(-0.55, 1.55), xticks=[0, 1, 2, 3])
        bx.set_yticks([1, 0], ["Periods 2–3", "Periods 3–4"] if p == 0 else ["", ""])
        bx.tick_params(axis="y", length=0)
        bx.spines["left"].set_visible(False)
    ax.text(origin[0] - 0.75, -0.78, "Period", ha="right", va="center", size=TICK)
    f.text(x_left + x_width * (origin[1] - 0.6) / x_span, 0.035, "Expected reduction (kW)",
           ha="center", va="center", size=LABEL)


def concept():
    f = plt.figure(figsize=(WIDTH, 2.14))
    letter(f, 0.003, 0.985, "a")
    letter(f, 0.5, 0.985, "b")
    example_panel(f)
    population_panel(f)
    save(f, "windows")


def durations():
    f = plt.figure(figsize=(WIDTH, 2.0))
    domains = [
        ("nhs", "Clinical sites"),
        ("electricity", "Electricity clients"),
        ("redset", "Database instances"),
    ]
    if all((root / "local" / d / "test" / "label.npy").exists() for d, _ in domains):
        from data import LOCAL, load
        from peak_spans import B, H, T

        rows = []
        for domain, _title in domains:
            data = load(domain, "test", "label")
            meta = pd.read_csv(LOCAL / domain / "test" / "index.csv")
            true = data[:, :, :-1].reshape(-1, B, H, T).sum(3).cumsum(2)
            q = np.stack([true[meta.j == j].mean(0) for j in sorted(meta.j.unique())]) * 100
            for b in [0, 1, 3]:
                v = q[:, b, :]
                band = np.quantile(v, [0.25, 0.75], axis=0)
                for j, h in enumerate(np.arange(1, 13) / 2):
                    rows.append(
                        dict(
                            domain=domain,
                            band=b + 1,
                            hours=h,
                            mean=v.mean(0)[j],
                            q25=band[0, j],
                            q75=band[1, j],
                        )
                    )
        pd.DataFrame(rows).to_csv(src / "duration_profiles.csv", index=False)
    summary = pd.read_csv(src / "duration_profiles.csv")
    at4 = summary[summary.hours == 4].set_index(["domain", "band"])["mean"].round(1)
    assert at4.loc[[("nhs", 1), ("nhs", 4), ("electricity", 1), ("electricity", 4),
                    ("redset", 1), ("redset", 4)]].tolist() == [85.0, 33.4, 82.2, 34.0, 89.4, 69.1]
    handles = []
    for i, (domain, title) in enumerate(domains):
        a = f.add_axes([0.075 + 0.318 * i, 0.29, 0.262, 0.58])
        letter(f, 0.004 if i == 0 else 0.075 + 0.318 * i - 0.032, 0.99, "abc"[i])
        a.axvline(4, color=gray, lw=0.6, ls=(0, (1, 1.6)), zorder=1)
        for band, c, ls, m in BANDS:
            v = summary[(summary.domain == domain) & (summary.band == band)]
            assert len(v) == 12
            a.fill_between(v.hours, v.q25, v.q75, fc=c, alpha=0.12, lw=0, zorder=2)
            (line,) = a.plot(v.hours, v["mean"], color=c, ls=ls, marker=m, ms=2.8, zorder=3)
            if i == 0:
                handles.append(line)
        a.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], xlim=(0.4, 6.1),
              xticks=[1, 2, 3, 4, 5, 6])
        a.set_title(title, pad=4)
        a.grid(axis="y", color=grid, lw=0.5)
        a.set_axisbelow(True)
        if i == 0:
            a.set_ylabel("Spans that fit (%)")
        else:
            a.set_yticklabels([])
    f.text(0.075 + 0.318 + 0.131, 0.145, "Available duration (h)", ha="center", va="center")
    f.text(0.4, 0.05, "Margin (% of historical mean)", ha="right", va="center", size=TICK)
    f.legend(handles, BAND_LABELS, loc="center left", ncol=3, bbox_to_anchor=(0.41, 0.05),
             borderpad=0, borderaxespad=0)
    save(f, "coverage")


if __name__ == "__main__":
    concept()
    durations()
