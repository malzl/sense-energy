"""Figure 4b: gain of the tree-based model from the calendar and from the temperature forecast,
at each lead where the input exists.

Main test: 239,703 readings, 77 sites, 69 dates. Calendar: LightGBM with time of day, weekday and
bank-holiday flag minus LightGBM on the meter history (five leads). Temperature: LightGBM with the
issued ECMWF control forecast of temperature and its heating and cooling values minus LightGBM
with meter and calendar. The forecast archive covers every test reading one and two days ahead, 4.4% of them
three days ahead and none at 7 and 14 days, so the temperature input was tested at one and two
days only. 95% intervals: 999 draws of 14-day date blocks. Below zero the input helped.

The leads sit at their true distance on the axis; the two series are set 0.12 days apart so that
their intervals do not cover each other.
"""

import _fig4 as F
import _paper as P
import pandas as pd

SERIES = {  # input -> (legend entry, marker, line style, offset in days)
    "calendar": ("calendar", F.TREE_MARKER, "-", -0.12),
    "temperature forecast": ("temperature forecast", F.TEMPERATURE_MARKER, "--", 0.12),
}


def main():
    changes = F.tree_changes()
    coverage = pd.read_csv(F.HORIZONS / "weather_coverage.csv")
    coverage = coverage[(coverage.study == "main") & (coverage.split == "scheduled_test")]
    coverage = coverage.set_index("issue_days_before_target").coverage
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    for name, (label, marker, style, shift) in SERIES.items():
        part = changes[changes.input == name].sort_values("lead")
        x = part.lead + shift
        ax.plot(
            x,
            part.change,
            color=F.TREE,
            linestyle=style,
            linewidth=P.st.LINEWIDTH["secondary"],
            zorder=1,
        )
        for xi, r in zip(x, part.itertuples(index=False), strict=True):
            F.interval(ax, xi, r.change, r.lo, r.hi, F.TREE, marker)
        ax.plot(
            [],
            [],
            label=label,
            linestyle=style,
            linewidth=P.st.LINEWIDTH["secondary"],
            **{k: v for k, v in F.marker_style(F.TREE, marker).items() if k != "linestyle"},
        )
    ax.set(
        xlim=(0.3, 14.7),
        xticks=P.LEADS,
        ylim=(-0.65, 0.1),
        yticks=[-0.6, -0.4, -0.2, 0],
        xlabel="Lead time (days)",
        ylabel=F.CRPS_CHANGE_TWO_LINES,
    )
    P.st.style_axis(ax, grid="y")
    P.st.add_bottom_legend(ax, anchor_y=-0.2, bottom=0.27)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.985)
    F.full_width(fig)
    data = changes.rename(columns={"lead": "lead_days", "change": "crps_change_points"})
    data["readings_with_temperature_forecast_pct"] = (
        100 * coverage.reindex(data.lead_days)
    ).to_numpy()
    P.save(fig, "fig4b_gain_by_lead", data=data.round(5))


if __name__ == "__main__":
    main()
