"""Figure 3a: the forecast task. Five issue times before one target day.

Each forecast is issued at 16:30, 1, 2, 3, 7 or 14 days before the target day, and gives the 48
half-hours of that day (shaded). The panel is a diagram of the design (``horizon_design.at_lead``),
not a result: times are relative to the start of the target day, so it holds for each of the 69
target dates.

The design read the meter stamps as UTC. In British Summer Time the issue therefore falls at 15:30
and the scored day runs from 23:00 to 23:00 on the local clock; the diagram shows the nominal
times.
"""

import _paper as P
import pandas as pd

ISSUE_HOUR = 16.5  # 16:30


def main():
    fig, ax = P.st.figure(P.st.WIDE_SINGLE)
    rows = pd.DataFrame({"lead_days": P.LEADS})
    rows["issue_days_from_target_day_start"] = -rows.lead_days + ISSUE_HOUR / 24
    rows["target_day_start_days"], rows["target_day_end_days"] = 0.0, 1.0
    ax.axvspan(0, 1, color=P.st.COLORS["light_grey"], alpha=0.45, lw=0)
    ax.plot(
        rows.issue_days_from_target_day_start,
        range(len(rows)),
        ls="none",
        marker="o",
        color=P.ROLE_COLORS["observed"],
    )
    ax.set(
        xlim=(-14.6, 1.6),
        ylim=(-0.6, len(rows) - 0.4),
        xlabel="Time from the start of the target day (days)",
        ylabel="Lead (days)",
    )
    ax.set_xticks([-14, -7, -3, -2, -1, 0, 1])
    ax.set_xticklabels(["−14", "−7", "−3", "−2", "−1", "0", "1"])
    ax.set_yticks(range(len(rows)), [str(k) for k in rows.lead_days])
    P.st.style_axis(ax, grid="y")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.975, bottom=0.24)  # axes as in panel b
    P.save(fig, "fig3a_meta_design", data=rows)


if __name__ == "__main__":
    main()
