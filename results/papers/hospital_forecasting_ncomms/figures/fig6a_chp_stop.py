"""Figure 6a: stops of an on-site combined heat and power (CHP) plant at one anonymous site.

Daily mean grid import over the test year (1 June 2025 to 8 May 2026) at the acute site of the
briefing's plant explainer, as the step detector saw it: bank holidays and 24 December to
2 January left out, the site's weekday pattern removed (each weekday divided by its median ratio
to the site median over the whole record). Plant-on level: centred rolling 25th percentile over
43 days. Threshold: plant-on level plus half the plant's electrical capacity (estates return
2024/25). Step days (shaded): runs of at least two consecutive days at or above the threshold.

Import is drawn in % of the plant's electrical capacity, not in kW: a step is then read directly
as a share of the plant's output, and the artwork and the data file carry no absolute size of the
site (the capacity is public and could point to the site).

The frozen example of the step analysis (``drivers/plant/h2_step_example_daily.csv``) covers 82
days; this script extends it to the test year with the same functions
(``code/scripts/drivers/plant/h2_chp_steps.py``) and checks that the 82 days and the site's step
events (``h2_step_events.csv``) are reproduced exactly. The site is found by its example step;
its code is a join key only and is never written. The days of the daily panel run from 23:00 to
23:00 wall-clock time in summer (as the forecast design does), which moves a daily mean little.
"""

import sys

import _paper as P
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(P.ROOT / "code/scripts/drivers/plant"))
import common as plant  # noqa: E402
import h2_chp_steps as steps  # noqa: E402

RESULTS = P.DRIVERS / "plant"
STEP_COLOR = P.st.COLORS["orange"]


def series() -> pd.DataFrame:
    frozen = pd.read_csv(RESULTS / "h2_step_example_daily.csv", parse_dates=["date"])
    events = pd.read_csv(RESULTS / "h2_step_events.csv", parse_dates=["start", "end"])
    events = events[events.rule.eq("absolute")]
    first = frozen.loc[frozen.in_step, "date"]
    capacity = float(frozen.capacity_kw.iloc[0])
    match = events[
        events.start.eq(first.min())
        & events.end.eq(first.max())
        & np.isclose(events.chp_elec_kw, capacity)
    ]
    assert len(match) == 1, "the example step must identify one site"
    code = match.site_code.iloc[0]

    panel, _, _ = plant.daily_panel()
    adjusted = steps.adjusted(panel[panel.site_code.eq(code)]).set_index("date").kw_adj
    full = adjusted.reindex(pd.date_range(adjusted.index.min(), adjusted.index.max(), freq="D"))
    level = full.rolling(steps.WINDOW, center=True, min_periods=21).quantile(steps.QUANTILE)
    out = pd.DataFrame(
        {
            "import_pct": 100 * full / capacity,
            "plant_on_level_pct": 100 * level / capacity,
            "threshold_pct": 100 * level / capacity + 100 * steps.ABS_SHARE,
            "step_day": False,
        }
    )
    own = events[events.site_code.eq(code)]
    for event in own.itertuples():
        out.loc[event.start : event.end, "step_day"] = True
    # the rule applied here gives the archived events, and the archived example is reproduced
    flag = (full >= level + steps.ABS_SHARE * capacity).to_numpy()
    run = pd.Series(flag).groupby(np.cumsum(flag != np.roll(flag, 1))).transform("size").to_numpy()
    assert np.array_equal(flag & (run >= steps.MIN_RUN), out.step_day.to_numpy())
    check = out.loc[frozen.date]
    assert np.allclose(check.import_pct, 100 * frozen.kw / capacity, equal_nan=True)
    assert np.allclose(check.plant_on_level_pct, 100 * frozen.baseline_kw / capacity)
    out = out.loc[P.TEST[0] : P.TEST[1]]
    return out.rename_axis("date").reset_index()


def main():
    data = series()
    fig, ax = P.st.figure(P.st.WIDE_SHORT)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.97)  # the panel fills the 7.2 in
    half_day = pd.to_timedelta(12, unit="h")
    block = (data.step_day != data.step_day.shift()).cumsum()
    for _, run in data[data.step_day].groupby(block[data.step_day]):
        left, right = run.date.min() - half_day, run.date.max() + half_day
        ax.axvspan(left, right, color=STEP_COLOR, alpha=0.35, lw=0)
    ax.plot(
        data.date,
        data.threshold_pct,
        color=P.st.COLORS["grey"],
        lw=P.st.LINEWIDTH["reference"],
        ls=":",
        label="threshold: plant-on level plus half the plant's capacity",
    )
    ax.plot(
        data.date,
        data.plant_on_level_pct,
        color=P.st.COLORS["grey"],
        lw=P.st.LINEWIDTH["secondary"],
        ls="--",
        label="plant-on level",
    )
    ax.plot(
        data.date,
        data.import_pct,
        color=P.ROLE_COLORS["observed"],
        lw=P.st.LINEWIDTH["secondary"],
        label="daily mean import",
    )
    ax.set_ylim(0, None)
    ax.set_xlim(pd.Timestamp(P.TEST[0]) - half_day, pd.Timestamp(P.TEST[1]) + half_day)
    ax.set_ylabel("Grid import, weekday pattern\nremoved (% of plant capacity)")
    months = pd.date_range(P.TEST[0], P.TEST[1], freq="MS")
    ax.set_xticks(months)
    ax.set_xticklabels(
        [
            m.strftime("%b %Y") if i == 0 or m.month == 1 else m.strftime("%b")
            for i, m in enumerate(months)
        ]
    )
    handles, labels = ax.get_legend_handles_labels()
    handles = handles[::-1] + [Patch(color=STEP_COLOR, alpha=0.35, lw=0)]
    labels = labels[::-1] + ["step days"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, anchor_y=-0.15, bottom=0.30)
    P.save(fig, "fig6a_chp_stop", data=data.round(1))


if __name__ == "__main__":
    main()
