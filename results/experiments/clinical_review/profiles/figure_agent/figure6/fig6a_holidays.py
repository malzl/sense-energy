"""Fig. 6a: the bank holiday calendar on each weekday bank holiday, and the mean gain.

Left: mean CRPS on each of the 29 weekday bank holidays (equal-site mean over the sites scored
that day, ``data/fig6a_dates.csv``) for Chronos-3 Large one day ahead with meter history only
(open circle) and with the holiday calendar (filled circle), joined per date. The 22 earlier
dates (January 2023 to May 2025, a retrospective assessment) sit apart from, and are drawn
smaller than, the 7 test dates (August 2025 to May 2026), which are named. Both arms use the same
site-days and the archive's 13 quantile levels.

Right: mean gain (history only minus calendar, percentage points; positive favours the calendar)
with 95 % intervals: earlier and test holidays resample holiday periods (Christmas to New Year
and Easter kept together; 15 and 4 periods), the 333 ordinary test days resample common 14-day
calendar blocks across sites (``data/fig6a_summary.csv``).
"""

import numpy as np
import pandas as pd
from _fig6 import CHRONOS, CONNECTOR, CRPS, DATA, FULL, GAIN, TEXT, F, N, axes_mm, canvas, figure
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

NAME = "fig6a_holidays"
HEIGHT = 52.0
AX = dict(x=12.0, y=15.0, w=100.0, h=31.5)
SUM = dict(x=134.5, y=15.0, w=31.0, h=25.0)
EARLY_STEP, GAP, TEST_STEP = 1.0, 1.6, 1.65  # x units
SIZE = {"earlier": 0.78, "test": 1.0}  # marker scale


def positions(d):
    early = d["sample"].eq("earlier").to_numpy()
    x = np.zeros(len(d))
    x[early] = np.arange(early.sum()) * EARLY_STEP
    x[~early] = (early.sum() - 1) * EARLY_STEP + GAP + np.arange((~early).sum()) * TEST_STEP
    return x


def main():
    d = pd.read_csv(DATA / "fig6a_dates.csv", parse_dates=["day"])
    s = pd.read_csv(DATA / "fig6a_summary.csv")
    assert len(d) == 29 and d["sample"].value_counts().to_dict() == {"earlier": 22, "test": 7}
    assert np.allclose(d.gain, d.history_only_crps - d.with_calendar_crps)
    d["x"] = positions(d)

    fig = figure(FULL, HEIGHT)
    cv = canvas(fig)
    ax = axes_mm(fig, **AX)
    base = N.MARKER * 1.05
    for sample, part in d.groupby("sample"):
        k = SIZE[sample]
        for r in part.itertuples():
            ax.plot([r.x, r.x], [r.history_only_crps, r.with_calendar_crps], color=CONNECTOR,
                    lw=N.LW["secondary"] * k, solid_capstyle="butt", zorder=1)  # fmt: skip
        ax.plot(part.x, part.history_only_crps, "o", ms=base * k, mfc=N.OPEN_FACE, mec=CHRONOS,
                mew=N.OPEN_EDGE * k, zorder=3)  # fmt: skip
        ax.plot(part.x, part.with_calendar_crps, "o", ms=base * k, mfc=CHRONOS, mec="white",
                mew=N.MARKER_EDGE * 0.6, zorder=4)  # fmt: skip
    ax.set_xlim(d.x.min() - 0.9, d.x.max() + 0.9)
    ax.set_ylim(0, 35)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel(CRPS)
    ax.set_xticks(d.x)
    test = d["sample"].eq("test")
    ax.set_xticklabels(
        [f"{t.day}\n{t:%b}" if is_test else "" for t, is_test in zip(d.day, test, strict=True)]
    )
    ax.tick_params(axis="x", length=N.TICK_LENGTH * 0.8)

    # Year rows under the dates and the two sample names above them (facet names).
    tr = blended_transform_factory(ax.transData, cv.transData)
    for (_sample, year), part in d.groupby(["sample", d.day.dt.year]):
        F.text(cv, part.x.mean(), AX["y"] - 9.4, str(year), ha="center", va="center", transform=tr)
    for sample, name in (("earlier", "22 earlier holidays"), ("test", "7 test holidays")):
        part = d[d["sample"].eq(sample)]
        F.text(
            cv, part.x.mean(), AX["y"] + AX["h"] + 2.6, name, ha="center", va="center", transform=tr
        )

    # Mean gain with 95 % intervals.
    sx = axes_mm(fig, **SUM)
    rows = [
        ("earlier holidays", "22 earlier\nholidays"),
        ("test holidays", "7 test\nholidays"),
        ("ordinary test days", "333 ordinary\ntest days"),
    ]
    assert s["sample"].tolist() == [r[0] for r in rows]
    assert s.dates.tolist() == [22, 7, 333]
    for i, (key, _) in enumerate(rows):
        r = s.set_index("sample").loc[key]
        y = len(rows) - 1 - i
        sx.plot([r.lo, r.hi], [y, y], **N.INTERVAL)
        sx.plot([r.gain], [y], **N.MEAN_MARKER)
    sx.set_yticks(range(len(rows)))
    sx.set_yticklabels([lab for _, lab in rows][::-1])
    sx.tick_params(axis="y", length=0)
    sx.spines["left"].set_visible(False)
    sx.set_ylim(-0.6, len(rows) - 0.4)
    sx.set_xlim(-1.0, 11.0)
    sx.set_xticks([0, 5, 10])
    N.reference(sx, x=0.0)
    sx.set_xlabel(GAIN.replace(" (", "\n("), labelpad=2)

    # Key for the left part, above the gain rows.
    handles = [
        Line2D(
            [], [], ls="none", marker="o", ms=base, mfc=N.OPEN_FACE, mec=CHRONOS, mew=N.OPEN_EDGE
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=base,
            mfc=CHRONOS,
            mec="white",
            mew=N.MARKER_EDGE * 0.6,
        ),
    ]
    labels = ["meter history only", "with bank holiday calendar"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=((SUM["x"] - 14.5) / FULL, (HEIGHT - 2.2) / HEIGHT),
               bbox_transform=fig.transFigure, frameon=False, ncol=1, handletextpad=0.4, borderaxespad=0,
               labelspacing=0.45, fontsize=TEXT)  # fmt: skip

    out = d.drop(columns=["x"]).assign(day=d.day.dt.strftime("%Y-%m-%d"))
    data = pd.concat([out.assign(part="dates"), s.assign(part="summary")], ignore_index=True)
    N.save(fig, NAME, data=data)


if __name__ == "__main__":
    main()
