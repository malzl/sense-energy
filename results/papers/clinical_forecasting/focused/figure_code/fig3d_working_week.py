"""Fig. 5b: the calendar helps most at sites whose daytime imports fall most at weekends.

Data: per site (77), ``contrast_pct`` = weekend reduction in 08:00-18:00 imports over the 12 weeks
before each issue (% of weekday daytime imports) and ``change`` = change in CRPS from adding the
bank-holiday calendar to Chronos-3 Large (percentage points), both averaged over the site's
holidays; and the least-squares line fitted to the 2,140 site-days, which models the gain =
-change: gain = intercept + slope x reduction / 100 (``calendar/calendar_regression.csv``).

The frozen ``calendar/fig3d_working_week_data.csv`` of the draft carries only the two-way
inpatient grouping, so ``site_points`` recomputes the 77 site means with the code path of
``calendar/calendar_scores.py`` (``events``, the holiday cases and ``regression``; nothing is
written there) to attach the three site groups, and asserts that every point and the fitted line
reproduce the frozen files. The points, the line and every number are unchanged.

Encoding: the three site groups as everywhere in the draft (GROUP3 colours with GROUP3_MARKER
shapes; acute on top). All 77 points are drawn, including the two sites near -45 points. The
fitted line is drawn in neutral grey (a regression, not a forecast model) over the observed range
of the site means only. Dashed line: no change.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

FIT_COLOR = N.SECONDARY
CALENDAR = N.DRAFT / "calendar"


def site_points() -> pd.DataFrame:
    """Site means of the frozen panel with their three-way site group (no site identifier)."""
    if str(CALENDAR) not in sys.path:
        sys.path.append(str(CALENDAR))
    import calendar_scores as cs

    N.configure()
    a, roster = cs.load_panel()
    c = cs.events(a, roster)
    h = c[c.group == "holiday"].copy()  # as in calendar_scores.holiday
    assert len(h) == 2141
    h["contrast"] = cs.contrast(h, a, zip(h.j, h["last"], strict=True))  # as in regression
    h = h.dropna(subset=["contrast"]).copy()
    assert len(h) == 2140
    h["gain"] = -h.change
    site = h.groupby("j").agg(
        group=("group_site", "first"), contrast=("contrast", "mean"), change=("change", "mean")
    )
    site["contrast_pct"] = 100 * site.contrast
    intercept, slope = np.linalg.lstsq(np.c_[np.ones(len(h)), h.contrast], h.gain, rcond=None)[0]
    fit = pd.read_csv(CALENDAR / "calendar_regression.csv").iloc[0]
    np.testing.assert_allclose([intercept, slope], [fit.intercept_gain, fit.slope_gain], rtol=1e-6)
    frozen = pd.read_csv(CALENDAR / "fig3d_working_week_data.csv")
    mine = site.sort_values(["group", "contrast_pct"]).reset_index()
    assert (mine.group == frozen.group).all()
    np.testing.assert_allclose(
        mine[["contrast_pct", "change"]], frozen[["contrast_pct", "change"]], atol=1e-6
    )
    r = roster.set_index("j").reindex(mine.j)
    mine["group"] = np.select(
        [r.acute.to_numpy(), r.inpatient.to_numpy()], ["acute", "other inpatient"], "other clinical"
    )
    assert mine.group.value_counts().to_dict() == {
        "other clinical": 40,
        "other inpatient": 26,
        "acute": 11,
    }
    return mine[["group", "contrast_pct", "change"]]


def main():
    fit = pd.read_csv(CALENDAR / "calendar_regression.csv").iloc[0]
    data = site_points()

    fig, ax = N.panel("half", F.FIG4_ROW1, legend_rows=1)
    N.style_axis(ax)
    N.reference(ax, y=0)
    x = np.array([data.contrast_pct.min(), data.contrast_pct.max()])
    line = -(fit.intercept_gain + fit.slope_gain * x / 100.0)
    ax.plot(x, line, color=FIT_COLOR, lw=N.LW["secondary"], solid_capstyle="butt", zorder=2)
    for z, g in enumerate(reversed(N.GROUP3_ORDER)):  # acute on top
        part = data[data.group.eq(g)]
        ax.plot(
            part.contrast_pct,
            part.change,
            ls="none",
            zorder=3 + z,
            **F.marker_style(True, N.GROUP3[g], halo=True, marker=N.GROUP3_MARKER[g]),
        )
    ax.set_xlim(0, 90)
    ax.set_xticks(range(0, 81, 20))
    ax.set_ylim(-48, 5)
    ax.set_yticks(range(-40, 1, 10))
    ax.set_xlabel(N.LABELS["weekend_reduction"])
    ax.set_ylabel(N.LABELS["crps_change"])

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            **F.marker_style(True, N.GROUP3[g], halo=True, marker=N.GROUP3_MARKER[g]),
        )
        for g in N.GROUP3_ORDER
    ]
    handles.append(Line2D([], [], color=FIT_COLOR, lw=N.LW["secondary"]))
    N.legend_below(
        fig, handles, [*N.GROUP3_ORDER, "fitted line"], handlelength=1.2, columnspacing=0.9
    )

    out = data.assign(
        fit_intercept_gain=fit.intercept_gain,
        fit_slope_gain=fit.slope_gain,
        fit_cases=int(fit.cases),
        line_x_min=x[0],
        line_x_max=x[1],
        line_change_at_min=line[0],
        line_change_at_max=line[1],
    )
    N.save(fig, "fig3d_working_week", data=out)
    print(f"slope per 10 points: {fit.slope_gain / 10:.2f}; line {line.round(2)} over {x.round(1)}")
    print(data.groupby("group")[["contrast_pct", "change"]].median().round(1).to_string())


if __name__ == "__main__":
    main()
