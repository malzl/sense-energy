"""Figure 2a: what a one-day-ahead forecast from the meter history looks like (one week, one site).

Chronos-3 Large reading all available history up to 32,768 half-hours, no covariates, lead 1 (each
day issued at 16:30 local time on the day before): median (blue line), central 50% interval (0.25
to 0.75 quantiles, darker band) and 80% interval (0.10 to 0.90, lighter band), and the original
readings (black), in kWh per half-hour, over seven consecutive test days at one site.

Choice of site and week, by rule (never by eye):
- site: among the sites with inpatient beds, the one whose site-scaled WIS of this forecast at
  lead 1 over the whole test year is closest to the median of those sites (ties: lower index);
- week: the first Monday-to-Sunday week starting on or after 1 October 2025 with no bank holiday
  and no clock-change day, in which all seven days are eligible lead-1 test cases at that site and
  all 48 half-hours of each day hold an original reading (so every plotted half-hour is scored).
The site is described only as an inpatient site; the data file holds its anonymous index.
The import axis is not forced to zero: the panel shows the shape of one site's forecast, and a
zero baseline would leave half of it empty (choice recorded here, as the specification asks).

Sources: ``fig2_scores/sites.csv`` (selection), the forecast file and ``panel.npz`` (readings).
"""

import _fig2 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

WEEK_FROM = pd.Timestamp("2025-10-01")
LEAD = 1


def choose_site():
    s = F.sites()
    s = s[s.lead.eq(LEAD) & s.model.eq(F.REFERENCE)]
    idx = F.site_index()
    s = s.merge(idx[["site", "group"]], on="site", validate="1:1")
    inpatient = s[s.group.eq("inpatient")].copy()
    median = float(inpatient.wis.median())
    inpatient["distance"] = (inpatient.wis - median).abs()
    pick = inpatient.sort_values(["distance", "site"]).iloc[0]
    j = int(idx.set_index("site").j[pick.site])
    return j, pick, median, len(inpatient)


def choose_week(j, cases, a):
    """First qualifying week (see the module docstring) and the rejected earlier candidates."""
    days = P.v2_panel()[1].set_index("date")
    mine = cases[cases.j.eq(j)].set_index("day")
    rejected = []
    monday = WEEK_FROM + pd.Timedelta(days=int((7 - WEEK_FROM.dayofweek) % 7))
    while monday + pd.Timedelta(days=6.0) <= pd.Timestamp(P.TEST[1]):
        week = pd.date_range(monday, periods=7, freq="D")
        why = None
        if days.loc[week, "holiday"].any():
            why = "bank holiday"
        elif days.loc[week, "clock_change"].any():
            why = "clock change"
        elif not week.isin(mine.index).all():
            why = "a day is not an eligible test case"
        else:
            first = mine.loc[week, "first"].to_numpy()
            y = a["y"][first[:, None] + np.arange(48), j]
            if not np.isfinite(y).all():
                why = f"{int((~np.isfinite(y)).sum())} half-hours without an original reading"
        if why is None:
            return week, rejected
        rejected.append(dict(monday=str(monday.date()), reason=why))
        monday += pd.Timedelta(days=7)
    raise RuntimeError("no qualifying week in the test period")


def main():
    common, score = F.v2()
    a, _ = common.load_panel()
    cases = score.test_cases(LEAD)
    j, pick, median, n_inpatient = choose_site()
    week, rejected = choose_week(j, cases, a)

    rows = cases.index[cases.j.eq(j) & cases.day.isin(week)].to_numpy()
    rows = rows[np.argsort(cases.day.to_numpy()[rows])]
    q = np.load(F.forecast_file(F.REFERENCE, LEAD), mmap_mode="r")[rows].astype("float64")
    first = cases["first"].to_numpy()[rows]
    y = a["y"][first[:, None] + np.arange(48), j].astype("float64")
    lv = list(common.LEVELS)
    k = {p: lv.index(p) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}

    t = (np.arange(7)[:, None] + (np.arange(48)[None, :] + 0.5) / 48).ravel()  # days from Monday
    data = pd.DataFrame(
        {
            "site": int(pick.site),
            "group": "inpatient",
            "date": np.repeat(week.strftime("%Y-%m-%d"), 48),
            "slot": np.tile(np.arange(48), 7),
            "x_days_from_monday": t,
            "observed_kwh": y.ravel(),
            **{f"q{int(round(100 * p)):02d}_kwh": q[:, :, k[p]].ravel() for p in k},
        }
    )

    fig, ax = P.st.figure((7.2, 2.4))  # wide/short format, lowest allowed height
    blue = F.ROLE_COLORS["foundation"]
    for lo, hi in ((0.1, 0.9), (0.25, 0.75)):
        for d in range(7):  # one band per issue (day), so bands do not join across midnight
            part = slice(48 * d, 48 * (d + 1))
            ax.fill_between(
                t[part],
                data[f"q{int(round(100 * lo)):02d}_kwh"].to_numpy()[part],
                data[f"q{int(round(100 * hi)):02d}_kwh"].to_numpy()[part],
                color=blue,
                alpha=P.st.BAND_ALPHA,
                lw=0,
            )
    lw = P.st.LINEWIDTH["secondary"]
    for d in range(7):
        part = slice(48 * d, 48 * (d + 1))
        ax.plot(t[part], data.q50_kwh.to_numpy()[part], color=blue, lw=lw)
    ax.plot(t, data.observed_kwh, color=F.OBSERVED_COLOR, lw=lw)

    ax.set_xlim(0, 7)
    ax.set_xticks(np.arange(8))
    ax.set_xticklabels([])
    ax.set_xticks(np.arange(7) + 0.5, minor=True)
    ax.set_xticklabels([f"{d:%a} {d.day} {d:%b}" for d in week], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Local time")
    ax.set_ylabel("Grid import\n(kWh per half-hour)")

    inner = 1 - (1 - P.st.BAND_ALPHA) ** 2  # the 50% band lies on top of the 80% band
    handles = [
        Line2D([], [], color=F.OBSERVED_COLOR, lw=lw),
        Line2D([], [], color=blue, lw=lw),
        Patch(facecolor=blue, alpha=inner, lw=0),
        Patch(facecolor=blue, alpha=P.st.BAND_ALPHA, lw=0),
    ]
    labels = ["observed", "median forecast", "50% interval", "80% interval"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, anchor_y=-0.24, bottom=0.30)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.97)
    F.pin_width(fig)
    P.save(fig, "fig2a_fan", data=data.round(4))

    inside80 = ((y >= q[:, :, k[0.1]]) & (y <= q[:, :, k[0.9]])).mean()
    inside50 = ((y >= q[:, :, k[0.25]]) & (y <= q[:, :, k[0.75]])).mean()
    print(
        f"site index {int(pick.site)} (inpatient): test-year WIS {pick.wis:.2f}% against the "
        f"inpatient median {median:.2f}% ({n_inpatient} sites); week {week[0].date()} to "
        f"{week[-1].date()}; rejected earlier weeks: {rejected}"
    )
    print(f"this week: inside 80% interval {100 * inside80:.1f}%, inside 50% {100 * inside50:.1f}%")


if __name__ == "__main__":
    main()
