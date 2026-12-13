"""Figure 3g: calibration one day ahead. Observed share below each forecast percentile.

Share of the 239,703 readings below each issued percentile: all 103 percentiles of Chronos-3 Large
and the 13 of LightGBM with calendar and of weekly persistence (``quantiles.csv`` of the
scorecard). On the diagonal the forecast percentile and the observed share agree.

Ties: a reading equal to the percentile counts half (the mean of the archived shares "below" and
"at or below"). The meters report in steps of 0.1 kWh and the percentiles of weekly persistence are
past readings plus past errors, so 0.3 to 8.0% of its readings equal a percentile (8.0% at the
median: 46.8% below, 54.8% at or below). The briefing counted strictly below. LightGBM and
Chronos-3 Large have no ties (under 0.001 points).

The recalibrated Chronos-3 Large relabels its percentiles with the shares observed on earlier test
dates (``calibration/reliability.csv``, method ``levels``; share at or below, all 69 dates: a date
with fewer than four earlier dates keeps the issued forecast).
"""

import _fig3 as F
import _paper as P
import pandas as pd

LEAD = 1
# series -> (scorecard model, legend entry, line style, marker at each level)
SERIES = {
    "weekly_persistence": ("weekly_persistence", F.legend_name("weekly_persistence"), "-", True),
    "lgb_q_calendar": ("lgb_q_calendar", F.legend_name("lgb_q_calendar"), "-", True),
    "large_c32768": ("large_c32768", F.legend_name("large_c32768"), "-", False),
    "recalibrated": ("large_c32768", "Chronos-3 Large, recalibrated", "--", False),
}


def main():
    curves = pd.read_csv(P.SCORES / "quantiles.csv").query("lead == @LEAD")
    recal = pd.read_csv(P.STUDY / "calibration/reliability.csv").query(
        "lead == @LEAD and model == 'levels'"
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    ax.plot([0, 100], [0, 100], **P.st.REFERENCE_LINE, zorder=1)
    records = []
    for name, (model, label, line, marks) in SERIES.items():
        if name == "recalibrated":
            frame = pd.DataFrame(
                {
                    "forecast_percentile": 100 * recal.level.to_numpy(),
                    "below_pct": float("nan"),
                    "at_or_below_pct": 100 * recal.observed.to_numpy(),
                }
            )
            frame["observed_share_pct"] = frame.at_or_below_pct
        else:
            rows = curves[curves.model.eq(model)].sort_values("level")
            frame = pd.DataFrame(
                {
                    "forecast_percentile": 100 * rows.level.to_numpy(),
                    "below_pct": rows.below_pct.to_numpy(),
                    "at_or_below_pct": rows.at_or_below_pct.to_numpy(),
                }
            )
            frame["observed_share_pct"] = (frame.below_pct + frame.at_or_below_pct) / 2
        ax.plot(
            frame.forecast_percentile,
            frame.observed_share_pct,
            color=F.color(model),
            ls=line,
            lw=P.st.LINEWIDTH["secondary"],
            marker=P.MODELS[model][2] if marks else None,
            markersize=3,
            label=label,
        )
        frame.insert(0, "lead_days", LEAD)
        frame.insert(0, "forecast", label)
        records.append(frame)
    ax.set(
        xlim=(0, 100),
        ylim=(0, 100),
        xlabel="Forecast percentile",
        ylabel="Readings below the percentile (%)",
    )
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(range(0, 101, 20))
    P.st.style_axis(ax, grid="both")
    P.st.add_bottom_legend(ax, lowercase=False, ncol=2, anchor_y=-0.2, bottom=0.31)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.975)
    P.save(fig, "fig3g_calibration", data=pd.concat(records, ignore_index=True).round(4))


if __name__ == "__main__":
    main()
