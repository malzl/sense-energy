"""Fig. 4a: CRPS on every weekday bank holiday, from meter readings alone and with the calendar.

Data (frozen, not recomputed): ``calendar/fig3a_holiday_dates_data.csv`` of the draft, written by
``calendar/calendar_scores.py``. One row per weekday bank holiday (29, 2 January 2023 to
4 May 2026, in date order): equal-site mean CRPS of Chronos-3 Large one day ahead, in % of each
site's training-period mean import, from meter readings only (``baseline``) and with the
bank-holiday calendar (``calendar``). ``split``: confirm = the 22 earlier dates (filled points),
dev = the 7 dates of the main test period (open points); ``x`` = position in date order with a
one-date gap before the test period.

Encoding: grey = meter readings only (the reference forecast), Chronos blue = with the calendar;
a light line joins the two scores of a date. Each year is written once under its dates. CRPS is
a magnitude, so the axis starts at zero.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

SERIES = {
    "baseline": ("meter readings only", N.ROLE["rule"]),
    "calendar": ("with calendar", N.ROLE["foundation"]),
}


def main():
    data = pd.read_csv(N.DRAFT / "calendar/fig3a_holiday_dates_data.csv", parse_dates=["day"])
    assert len(data) == 29 and data.split.value_counts().to_dict() == {"confirm": 22, "dev": 7}
    fig, ax = N.panel("half", F.FIG4_ROW1, legend_rows=1)
    N.style_axis(ax, grid="y")
    for r in data.itertuples():
        ax.plot(
            [r.x, r.x],
            [r.baseline, r.calendar],
            color=N.NEUTRAL,
            lw=N.LW["secondary"],
            solid_capstyle="butt",
            zorder=2,
        )
    for split, part in data.groupby("split"):
        for col, (_, colour) in SERIES.items():
            ax.plot(
                part.x,
                part[col],
                ls="none",
                zorder=3,
                **F.marker_style(split == "confirm", colour, halo=True, marker="D"),
            )

    # Dates as minor ticks; each year written once under its dates (categorical axis in date order).
    ax.set_xticks(data.x, minor=True)
    years = data.groupby(data.day.dt.year).x.agg(["min", "max"])
    ax.set_xticks((years["min"] + years["max"]) / 2, [str(y) for y in years.index])
    ax.tick_params(axis="x", which="major", length=0)
    ax.set_xlim(data.x.min() - 0.9, data.x.max() + 0.9)
    ax.set_ylim(0, 35)
    ax.set_yticks(np.arange(0, 31, 10))
    ax.set_xlabel(N.LABELS["holiday_order"])
    ax.set_ylabel(N.LABELS["crps"])

    handles = [
        Line2D([], [], ls="none", **F.marker_style(True, c, halo=True, marker="D"))
        for _, c in SERIES.values()
    ]
    handles.append(
        tuple(
            Line2D([], [], ls="none", **F.marker_style(False, c, marker="D"))
            for _, c in SERIES.values()
        )
    )
    labels = [name for name, _ in SERIES.values()] + ["test period"]
    N.legend_below(fig, handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})

    out = data.assign(day=data.day.dt.strftime("%Y-%m-%d"), filled=data.split.eq("confirm"))
    out = out[["day", "period", "split", "filled", "x", "cases", "baseline", "calendar", "change"]]
    N.save(fig, "fig3a_holiday_dates", data=out)
    print(out.groupby("split")[["baseline", "calendar"]].mean().round(2))


if __name__ == "__main__":
    main()
