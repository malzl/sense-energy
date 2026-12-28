"""Fig. 1c: one real forecast from one issue, the next 336 half-hours, over a weekend and a bank holiday.

Week chosen on 22 December 2026 at Nicolas's request (a weekend and a bank holiday Monday), from
the candidates listed by ``example_holiday_week.py``. Data: ``private/example_week.csv`` and
``private/quantiles.csv`` (anonymous, this machine only), written by that script from the native
forecast cache. Chronos-3 Large with the same inpatient site's meter history alone, issued 16:30
local time on Thursday 30 April 2026: 129 preceding half-hours from 00:00 on Tuesday 28 April,
then 336 forecast half-hours through 16:30 on Thursday 7 May (103 native levels per step). The
week holds Saturday 2 and Sunday 3 May and the early May bank holiday, Monday 4 May.

- Every series is drawn on interval boundaries (steps): the first forecast half-hour runs from the
  issue to +0.5 h, the last ends at +168 h, so the fan starts at the issue line.
- Observations black; median blue dashed; central 50 % and 80 % intervals from the 25th/75th and
  10th/90th percentiles.
- Weekend days light grey and the bank holiday darker, the two tones of Fig. 3c.
- Top axis: elapsed hours 0, 24, ..., 168 at the 16:30 instants. Bottom axis: local dates.
- Right: the quantile key of the original panel, and a key line for the observed readings.
Production check: 312 of 336 readings inside the central 80 % interval.
"""

import numpy as np
import pandas as pd
from _layout import (
    FULL,
    HOLIDAY,
    PRIVATE,
    WEEKEND,
    F,
    N,
    axes_mm,
    bank_holidays,
    canvas,
    figure,
    private_csv,
    swatch,
)
from matplotlib.patches import Rectangle

NAME = "fig1c_week"
HEIGHT = 46.0
AX = dict(x=13.0, y=7.0, w=126.0, h=29.0)  # data axes (mm)
T0 = pd.Timestamp("2026-04-28")  # Tuesday 00:00
ISSUE = pd.Timestamp("2026-04-30 16:30")
END = ISSUE + pd.Timedelta(168, unit="h")  # Thursday 7 May 16:30
INSIDE = 312  # production check
MEDIAN_DASH = (0, (3.2, 1.6))
KEY = dict(x=146.0, w=2.2)  # quantile key (mm); vertical extent from the axes
YMAX = 3.0
LEVELS = {"q10": 0.10, "q25": 0.25, "q50": 0.50, "q75": 0.75, "q90": 0.90}


def days_since_t0(ts):
    return (pd.to_datetime(ts) - T0) / pd.Timedelta(1, unit="D")


def load():
    d = pd.read_csv(PRIVATE / "example_week.csv")
    assert d.role.value_counts().to_dict() == {"target": 336, "history": 129}
    start, end = pd.to_datetime(d.start_local), pd.to_datetime(d.end_local)
    assert start.iloc[0] == T0 and (end - start).eq(pd.Timedelta(30, unit="min")).all()
    assert (start.iloc[1:].to_numpy() == end.iloc[:-1].to_numpy()).all(), "intervals not contiguous"
    h, t = d[d.role.eq("history")], d[d.role.eq("target")]
    assert pd.Timestamp(h.end_local.iloc[-1]) == ISSUE == pd.Timestamp(t.start_local.iloc[0])
    assert pd.Timestamp(t.end_local.iloc[-1]) == END
    assert np.allclose(t.lead_end_h.to_numpy(), np.arange(1, 337) / 2)
    assert np.isfinite(d.observed_kwh).all() and d.observed_kwh.max() < YMAX
    q = t[[f"{k}_kwh" for k in LEVELS]].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all() and q.max() < YMAX
    assert int(t.inside_80.sum()) == INSIDE, "production check: readings inside the 80 % band"
    inside = (t.observed_kwh >= t.q10_kwh) & (t.observed_kwh <= t.q90_kwh)
    assert inside.astype(int).eq(t.inside_80.astype(int)).all()
    full = pd.read_csv(PRIVATE / "quantiles.csv")
    assert len(full) == 336 * 103 and full.groupby("start_local").size().eq(103).all()
    for k, lev in LEVELS.items():
        sel = full[np.isclose(full.level, lev)].set_index("start_local").quantile_kwh
        assert np.allclose(sel.loc[t.start_local].to_numpy(), t[f"{k}_kwh"].to_numpy())
    return d, t


def main():
    d, t = load()
    edges = np.append(days_since_t0(d.start_local).to_numpy(), days_since_t0(d.end_local.iloc[-1]))
    t_edges = np.append(
        days_since_t0(t.start_local).to_numpy(), days_since_t0(t.end_local.iloc[-1])
    )
    issue, end = days_since_t0(ISSUE), days_since_t0(END)

    fig = figure(FULL, HEIGHT)
    cv = canvas(fig)
    ax = axes_mm(fig, **AX)
    N.style_axis(ax)
    blue = N.ROLE["foundation"]
    lw = N.LW["secondary"]
    _, test = bank_holidays()
    shade = []
    for k, day in enumerate(pd.date_range(T0, END.normalize())):
        tone = HOLIDAY if day in test else WEEKEND if day.dayofweek >= 5 else None
        if tone:
            ax.axvspan(k, min(k + 1, end), color=tone, lw=0, zorder=0)
            shade.append((str(day.date()), "bank holiday" if tone == HOLIDAY else "weekend"))
    assert shade == [
        ("2026-05-02", "weekend"),
        ("2026-05-03", "weekend"),
        ("2026-05-04", "bank holiday"),
    ], shade
    ax.axvline(issue, color=F.INK, lw=N.LW["reference"], zorder=2)
    for lo, hi in (("q10", "q90"), ("q25", "q75")):
        ax.stairs(t[f"{hi}_kwh"], t_edges, baseline=t[f"{lo}_kwh"], fill=True, color=blue,
                  alpha=N.BAND_ALPHA, lw=0, zorder=1)  # fmt: skip
    ax.stairs(t.q50_kwh, t_edges, color=blue, lw=lw, ls=MEDIAN_DASH, baseline=None, zorder=3)
    ax.stairs(
        d.observed_kwh, edges, color=N.OBSERVED, lw=N.LW["reference"] * 1.3, baseline=None, zorder=4
    )

    ax.set_xlim(0, end)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("Grid demand (kWh per half-hour)")
    n_days = int(np.ceil(end))
    ax.set_xticks(np.arange(n_days))
    ax.set_xticklabels([])
    centres = [min(k + 0.5, (k + end) / 2) if k + 1 > end else k + 0.5 for k in range(n_days)]
    ax.set_xticks(centres, minor=True)
    days = pd.date_range(T0, periods=n_days)
    ax.set_xticklabels(
        [
            f"{x:%a} {x.day}" + (f" {x:%b}" if k == 0 or x.day == 1 else "")
            for k, x in enumerate(days)
        ],
        minor=True,
    )
    ax.tick_params(axis="x", which="minor", length=0)

    top = ax.secondary_xaxis("top")
    leads = np.arange(0, 169, 24)
    top.set_xticks(issue + leads / 24)
    top.set_xticklabels([str(h) for h in leads])
    top.set_xlabel("Hours after issue", labelpad=2.0)
    top.spines["top"].set_visible(False)
    top.tick_params(axis="x", length=N.TICK_LENGTH, width=N.LW["tick"])

    # Quantile key: continuous scale of quantile levels, shaded like the fan, median dashed.
    p0, p1 = AX["y"] + 12.0, AX["y"] + AX["h"]
    y_of = lambda p: p0 + p * (p1 - p0)  # noqa: E731
    x0 = KEY["x"]
    cv.add_patch(Rectangle((x0, p0), KEY["w"], p1 - p0, fc="white", **F.OUTLINE, zorder=1))
    for lo, hi in ((0.10, 0.90), (0.25, 0.75)):
        cv.add_patch(
            Rectangle(
                (x0, y_of(lo)),
                KEY["w"],
                y_of(hi) - y_of(lo),
                fc=blue,
                alpha=N.BAND_ALPHA,
                ec="none",
                zorder=2,
            )
        )
    cv.plot([x0, x0 + KEY["w"]], [y_of(0.5)] * 2, color=blue, lw=lw, ls=MEDIAN_DASH, zorder=3)
    for p in (0.10, 0.25, 0.50, 0.75, 0.90):
        cv.plot(
            [x0 + KEY["w"], x0 + KEY["w"] + 0.8],
            [y_of(p)] * 2,
            color=F.INK,
            lw=N.LW["tick"],
            zorder=3,
        )
        F.text(cv, x0 + KEY["w"] + 1.3, y_of(p), f"{round(100 * p)}", va="center")
    F.text(cv, x0 + KEY["w"] + 7.2, (p0 + p1) / 2, N.LABELS["quantile_level"], size=F.LABEL,
           rotation=90, ha="center", va="center")  # fmt: skip
    yk = AX["y"] + 8.0
    cv.plot([x0, x0 + 3.4], [yk, yk], color=N.OBSERVED, lw=N.LW["reference"] * 1.3)
    F.text(cv, x0 + 4.4, yk, "observed", va="center")
    swatch(cv, x0, yk - 3.5, WEEKEND, "weekend")
    swatch(cv, x0, yk - 7.0, HOLIDAY, "bank holiday")

    N.save(fig, NAME)
    private_csv(
        d.assign(x_start_days=edges[:-1].round(6), revealed_after_issue=d.role.eq("target")), NAME
    )
    print("inside 80%:", int(t.inside_80.sum()), "of", len(t))


if __name__ == "__main__":
    main()
