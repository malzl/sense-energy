"""Figure 6c: error of Chronos-3 Large by day of a CHP step, one and two days ahead.

Scored test days (every fifth day, 1 June 2025 to 8 May 2026) at the 11 sites with on-site CHP,
703 site-days at each lead, labelled by their day inside a step event of panel a's rule (eight of
the 11 sites have the plant capacity that the rule needs): no step, day 1, day 2, day 3 or later,
and the first day after the step ended. Error of a site-day: 100 x (sum of readings - sum of
median forecasts) / sum of readings; above zero the forecast was too low. Points: mean over
site-days; bars: 95% intervals from 3,999 draws of whole trusts (draws without a site-day of the
class are skipped). Frozen result: ``drivers/plant/h2_step_forecast_summary.csv``.
"""

import _paper as P
import numpy as np
import pandas as pd

CLASSES = {
    "no step": "no\nstep",
    "day 1": "day 1",
    "day 2": "day 2",
    "day 3 or later": "day 3\nor later",
    "day after": "day after\nthe end",
}
LEADS = {1: ("1 day ahead", -0.13, True), 2: ("2 days ahead", 0.13, False)}
BLUE = P.ROLE_COLORS["foundation"]


def main():
    table = pd.read_csv(P.DRIVERS / "plant/h2_step_forecast_summary.csv")
    table = table[table["class"].isin(CLASSES) & table.lead.isin(LEADS)]
    fig, ax = P.st.figure()
    fig.subplots_adjust(top=0.97)
    P.st.style_axis(ax, grid="y")
    P.st.reference_line(ax, 0)
    for lead, (label, shift, filled) in LEADS.items():
        part = table[table.lead.eq(lead)].set_index("class").loc[list(CLASSES)]
        ax.errorbar(
            np.arange(len(CLASSES)) + shift,
            part["mean"],
            yerr=[part["mean"] - part.lo, part.hi - part["mean"]],
            fmt=P.MODELS["large_c32768"][2],
            color=BLUE,
            mfc=BLUE if filled else "white",
            mec=BLUE,
            ms=P.st.MARKER_SIZE,
            mew=0.8,
            elinewidth=P.st.LINEWIDTH["secondary"],
            label=label,
        )
    ax.set_xticks(range(len(CLASSES)), list(CLASSES.values()))
    ax.set_xlim(-0.5, len(CLASSES) - 0.5)
    ax.set_ylabel("Reading minus median forecast\n(% of the day's import)")
    P.st.add_bottom_legend(ax, anchor_y=-0.24, bottom=0.42)
    P.save(fig, "fig6c_error_by_step_day", data=table.round(2))


if __name__ == "__main__":
    main()
