"""Figure 5c: change in site-scaled CRPS on bank holidays against Chronos-3 Large without an input.

Special-day study (2026-12-11), 210 site-days on 7 bank holidays, one day ahead. Each row is a
forecast minus Chronos-3 Large from the meter alone on the same site-days, with the 95% interval of
3,999 bootstrap draws of whole days. Below zero is better.
"""

import _fig5 as F
import _paper as P
import pandas as pd

ROWS = ["sunday", "tree_calendar", "chronos2", "pool", "flag"]


def main():
    paired = pd.read_csv(F.CALENDAR / "paired.csv")
    paired = paired[(paired.group == "bank holiday") & (paired.reference == "uni")]
    paired = paired.set_index("variant").loc[ROWS]
    frame = pd.DataFrame(
        dict(
            label=[F.VARIANTS[v][0] for v in ROWS],
            value=paired.change.to_numpy(),
            lo=paired.lo.to_numpy(),
            hi=paired.hi.to_numpy(),
            color=[F.VARIANTS[v][1] for v in ROWS],
            marker=[F.VARIANTS[v][2] for v in ROWS],
            filled=[F.VARIANTS[v][3] for v in ROWS],
        )
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0, axis="x")
    F.estimate_rows(ax, frame)
    ax.set(
        xlim=(-10, 8),
        xticks=range(-10, 9, 2),
        xlabel="Change in site-scaled CRPS against\nChronos-3 Large (percentage points)",
    )
    P.st.style_axis(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.37, right=0.975, top=0.975, bottom=0.3)
    F.full_canvas(fig)
    data = frame[["label", "value", "lo", "hi"]].assign(
        label=frame.label.str.replace("\n", " "),
        bias_change=paired.bias_change.to_numpy(),
        sites_better_share=paired.sites_better.to_numpy(),
    )
    data = data.rename(
        columns={
            "label": "forecast",
            "value": "crps_change_points",
            "bias_change": "bias_change_points",
        }
    )
    P.save(fig, "fig5c_holiday_changes", data=data.round(4))


if __name__ == "__main__":
    main()
