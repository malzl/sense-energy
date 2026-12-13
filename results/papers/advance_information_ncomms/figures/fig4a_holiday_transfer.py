"""Figure 4a: the working-week modifier predicts the holiday gain at trusts left out of its fit.

One pair of points per trust (18 trusts, 77 sites, 2,140 holiday site-days, 2 January 2023 to
4 May 2026): y, the observed mean change in site-scaled WIS on weekday bank holidays from adding
the holiday calendar (arm B minus arm A, Chronos-3 Large with all available history up to 32,768
half-hours, one-day lead; negative = the calendar helps), over the trust's holiday cases; x, the
mean change predicted for those cases (blue) by the line of change on pre-issue weekday-weekend
daytime contrast fitted to the other 17 trusts (the H4 modifier of advance.py, refitted without
the trust), and (grey) by the constant mean change of the other 17 trusts. A thin line joins the
two predictions of a trust. Dashed line: prediction equals observation (equal axes).

The score of advance.py (mean squared error over each held-out trust's cases, averaged over
trusts: 118.8 against 152.7 points^2, modifier better at 15 of 18 trusts) is reproduced and
asserted before drawing; it is a case-level error, while the points show trust means.

Sign convention of Figures 3 and 4: calendar minus history only (B - A); the source column gain is
A - B. Trusts carry an anonymous index (``_fig4.modifier_cases``).
Source: ``P.ADVANCE/modifier_cases.csv``, ``P.V2/roster.csv`` (trust used for grouping only).
"""

import _fig4 as F
import _paper as P
import numpy as np
from matplotlib.lines import Line2D

LIMITS = (-16.0, 4.0)
LEFT, BOTTOM, TOP = 0.17, 0.27, 0.975  # fractions of the square panel


def main():
    table = F.loto(F.modifier_cases())
    check = F.check_loto(table)

    fig, ax = P.st.figure(P.st.SQUARE)
    size = P.st.MARKER_SIZE
    for r in table.itertuples():
        ax.plot(
            [r.predicted_constant, r.predicted_modifier],
            [r.observed, r.observed],
            color=P.st.COLORS["light_grey"],
            lw=P.st.LINEWIDTH["reference"],
            zorder=2,
            solid_capstyle="butt",
        )
    for col, colour in (
        ("predicted_constant", F.CONSTANT_COLOR),
        ("predicted_modifier", F.MODIFIER_COLOR),
    ):
        ax.scatter(
            table[col],
            table.observed,
            s=size**2,
            facecolor=colour,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
    ax.plot(LIMITS, LIMITS, **P.st.REFERENCE_LINE, zorder=1)
    ax.set_xlim(*LIMITS)
    ax.set_ylim(*LIMITS)
    ticks = np.arange(LIMITS[0], LIMITS[1] + 0.1, 4)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Predicted " + F.CHANGE_LABEL)
    ax.set_ylabel("Observed " + F.CHANGE_LABEL)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=F.MODIFIER_COLOR, mec="white"),
        Line2D([], [], ls="none", marker="o", ms=size, mfc=F.CONSTANT_COLOR, mec="white"),
    ]
    labels = ["linear modifier model", "constant change"]
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, ncol=2, bottom=BOTTOM)
    # Square axes (equal limits and equal scales): the height fixes the width.
    fig.subplots_adjust(left=LEFT, right=LEFT + TOP - BOTTOM, top=TOP)
    F.pin_width(fig)

    data = table.copy()
    data["loto_mse_modifier"] = check["mse_modifier"]
    data["loto_mse_constant"] = check["mse_constant"]
    data["loto_trusts_better"] = check["trusts_better"]
    data["sign"] = "change = B - A (calendar minus history only); gain = A - B"
    P.save(fig, "fig4a_holiday_transfer", data=data.round(4))
    print(
        f"LOTO MSE modifier {check['mse_modifier']:.2f}, constant {check['mse_constant']:.2f}, "
        f"better at {check['trusts_better']} of {len(table)} trusts"
    )
    err_mod = (table.observed - table.predicted_modifier).abs()
    err_const = (table.observed - table.predicted_constant).abs()
    print(
        f"trust-mean absolute error: modifier {err_mod.mean():.2f}, constant {err_const.mean():.2f};"
        f" trust mean closer with modifier at {(err_mod < err_const).sum()} of {len(table)}"
    )
    print(table.drop(columns=["intercept_gain"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
