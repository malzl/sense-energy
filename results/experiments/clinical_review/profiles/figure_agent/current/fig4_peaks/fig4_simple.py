"""Fig. 4c and 4d, second version (user, 22 December 2026: the first was too complicated).

c  upper-weighted CRPS by day after issue, one line per service group (``data/upper_by_day.csv``)
d  one week of forecast and demand at two acute hospitals, with and without reported CHP units
   (``private/examples.npz`` from ``code/scripts/hospital_peaks/examples.py``, chosen by rule)
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from _current_fig45 import F, N, axes_mm, figure, np, pd, use_out  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

use_out(HERE)
HEIGHT = 60.0
GROUPS = {
    "Acute": "acute",
    "Other inpatient": "other inpatient",
    "Other clinical": "other clinical",
}
BLUE = N.ROLE["foundation"]
BANDS = {"80% interval": (0, 4, F.tint(BLUE, 0.25)), "50% interval": (1, 3, F.tint(BLUE, 0.55))}


def growth():
    d = pd.read_csv(HERE / "data/upper_by_day.csv")
    d = d[d.method.eq("Chronos-3 Large") & d.group.isin(GROUPS)]
    fig = figure(54.0, HEIGHT)
    ax = axes_mm(fig, 12.5, 15.0, 39.0, HEIGHT - 17.0)
    N.style_axis(ax)
    for k, (name, key) in enumerate(GROUPS.items()):
        g, m, colour = d[d.group.eq(name)], N.GROUP3_MARKER[key], N.GROUP3[key]
        x = g.lead_day + (k - 1) * 0.1
        ax.vlines(x, g.upper_lo95, g.upper_hi95, color=colour, lw=N.LW["secondary"], zorder=2)
        ax.plot(
            x,
            g.upper_pct,
            color=colour,
            lw=N.LW["secondary"],
            marker=m,
            ms=N.MARKER * N.MARKER_SCALE[m],
            mec="white",
            mew=N.LINE_MARKER_EDGE,
            zorder=3,
            label=key,
        )
    ax.set(
        xlim=(0.6, 7.4),
        ylim=(0, 8),
        xticks=range(1, 8),
        yticks=range(0, 9, 2),
        xlabel="Day after issue",
        ylabel="Upper-weighted CRPS\n(% of mean demand)",
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 5.0 / HEIGHT),
        ncol=3,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.4,
        handlelength=1.2,
        fontsize=N.FONT["tick"],
        borderpad=0,
    )
    N.save(fig, "errors_lead", data=d.round(4))


def examples():
    with np.load(HERE / "private/examples.npz") as f:
        q, y = f["q"], f["y"]
    fig = figure(111.0, HEIGHT)
    x = (np.arange(336) + 0.5) / 48
    top = 50 * np.ceil(max(y.max(), q.max()) / 50)
    left, h, gap = 13.0, 17.5, 5.5
    for k, name in enumerate(
        ("Acute hospital reporting CHP units", "Acute hospital reporting none")
    ):
        ax = axes_mm(fig, left, 15.0 + (1 - k) * (h + gap), 111.0 - left - 2.0, h)
        N.style_axis(ax)
        for lo, hi, colour in BANDS.values():
            ax.fill_between(x, q[k, :, lo], q[k, :, hi], color=colour, lw=0, zorder=1)
        ax.plot(x, q[k, :, 2], color=BLUE, lw=N.LW["secondary"], zorder=2)
        ax.plot(x, y[k], color=N.OBSERVED, lw=N.LW["reference"], zorder=3)
        ax.set(xlim=(0, 7), ylim=(0, top), xticks=range(8), yticks=np.arange(0, top + 1, 100))
        ax.tick_params(axis="x", labelbottom=k == 1)
        F.text(ax, 0, top * 1.05, name, ha="left", va="bottom", clip_on=False)
    ax.set_xlabel("Days after issue")
    fig.text(
        2.6 / 111,
        (15.0 + h + gap / 2) / HEIGHT,
        "Demand (% of mean)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=N.FONT["label"],
    )
    keys = [
        Line2D([], [], color=N.OBSERVED, lw=N.LW["reference"]),
        Line2D([], [], color=BLUE, lw=N.LW["secondary"]),
    ]
    keys += [Patch(fc=c, lw=0) for _, _, c in reversed(BANDS.values())]
    fig.legend(
        keys,
        ["observed", "forecast median", "50% interval", "80% interval"],
        loc="upper center",
        bbox_to_anchor=((left + 48) / 111, 5.0 / HEIGHT),
        ncol=4,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.5,
        handlelength=1.6,
        fontsize=N.FONT["tick"],
        borderpad=0,
    )
    N.save(fig, "errors_examples")


if __name__ == "__main__":
    growth()
    examples()
