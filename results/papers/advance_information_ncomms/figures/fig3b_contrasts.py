"""Figure 3b: what the holiday calendar changes, on holidays, around them and on ordinary days.

Paired change in site-scaled WIS, arm B (Chronos-3 Large with the bank-holiday indicator) minus
arm A (the same model reading meter history only), both with all available history up to 32,768
half-hours, one-day lead; negative = the calendar lowers the score. Points with 95% intervals:
- event rows (bank holiday; first working day after a holiday; the same weekday one week
  before, a placebo): mean over dates of the equal-site mean change, interval from a bootstrap
  over holiday periods (3,999 draws); filled = confirmatory dates (holidays from 2 January 2023
  to 26 May 2025), open = test-year (development) dates;
- ordinary test-year day: every non-holiday test day (1 June 2025 to 8 May 2026), and the switch
  policy (B on bank holidays, A otherwise) against A on every test day; equal-site mean change,
  interval from a 14-day block bootstrap over calendar blocks (3,999 draws). Both are test-year
  quantities and drawn open.
Rows from ``summary.json`` key H2 are drawn only once that key exists (the one-day test forecasts
of arm B finish after the event forecasts); the data file records whether they were drawn.

Source: ``P.ADVANCE/contrasts.csv`` (test H1) and ``summary.json`` (H2).
"""

import _fig3 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

EVENT_ROWS = {  # group -> label, top to bottom
    "holiday": "bank holiday",
    "after": "first working\nday after",
    "placebo": "same weekday one\nweek before (placebo)",
}
H2_ROWS = {  # (H2 subset, contrast) -> label
    ("ordinary", "flag_minus_history"): "ordinary\ntest-year day",
    ("all", "switch_minus_history"): "switch policy,\nevery test day",
}
OFFSET = 0.17  # vertical offset of the confirmatory (above) and test-year (below) estimates


def rows() -> pd.DataFrame:
    c = F.contrasts()
    c = c[c.test.eq("H1") & c.split.isin(["confirm", "dev"])]
    out = []
    for i, (group, label) in enumerate(EVENT_ROWS.items()):
        for split, dy in (("confirm", -OFFSET), ("dev", OFFSET)):
            r = c[c.group.eq(group) & c.split.eq(split)].iloc[0]
            out.append(
                dict(
                    row=i,
                    y=i + dy,
                    label=label.replace("\n", " "),
                    split=split,
                    estimate=r.estimate,
                    lo=r.lo,
                    hi=r.hi,
                    dates=int(r.dates),
                    periods=int(r.periods),
                    cases=int(r.cases),
                    level_without=r.level_without,
                    level_with=r.level_with,
                    interval="holiday-period bootstrap, 3,999 draws",
                    drawn=True,
                )
            )
    h2 = F.h2()
    for k, ((subset, key), label) in enumerate(H2_ROWS.items()):
        i = len(EVENT_ROWS) + k
        r = (h2 or {}).get(subset, {}).get(key)
        base = dict(row=i, y=i, label=label.replace("\n", " "), split="test year")
        if r is None:
            out.append(dict(base, drawn=False))
            continue
        out.append(
            dict(
                base,
                estimate=r["change"],
                lo=r["lo"],
                hi=r["hi"],
                sites=r["sites"],
                blocks=r["blocks"],
                interval="14-day block bootstrap, 3,999 draws",
                drawn=True,
            )
        )
    return pd.DataFrame(out)


def main():
    data = rows()
    shown = data[data.drawn]
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    size = P.st.MARKER_SIZE
    black = P.st.COLORS["black"]
    for r in shown.itertuples():
        filled = r.split == "confirm"
        ax.errorbar(
            r.estimate,
            r.y,
            xerr=[[r.estimate - r.lo], [r.hi - r.estimate]],
            fmt="o",
            ms=size,
            mfc=black if filled else "white",
            mec=black,
            mew=0.5 if filled else 1.0,
            ecolor=black,
            elinewidth=P.st.LINEWIDTH["secondary"],
            capsize=0,
            zorder=3,
        )
    P.st.reference_line(ax, 0.0, axis="x")
    labels = [*EVENT_ROWS.values(), *H2_ROWS.values()]
    n_rows = int(shown.row.max()) + 1
    ax.set_yticks(range(n_rows), labels[:n_rows])
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-9.5, 1.5)
    ax.set_xticks(np.arange(-8, 1.1, 2))
    ax.grid(True, axis="x", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel(F.CHANGE_LABEL)

    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=black, mec=black, mew=0.5),
        Line2D([], [], ls="none", marker="o", ms=size, mfc="white", mec=black, mew=1.0),
    ]
    names = ["confirmatory dates", "test-year dates"]
    legend = P.st.add_bottom_legend(ax, handles=handles, labels=names, bottom=0.30, anchor_y=-0.30)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.97)
    F.centre_legend(fig, ax, legend)
    F.pin_width(fig)
    P.save(fig, "fig3b_contrasts", data=data.round(4))
    cols = ["label", "split", "estimate", "lo", "hi", "drawn"]
    print(data[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
