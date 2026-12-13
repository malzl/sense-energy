"""Figure 5e: how often the 80% interval of the trust's daily peak held the observed peak.

Chronos-3 Large, one day ahead, 12 trusts, 433 trust-days on 69 test dates. The peak of a
trust-day is its largest half-hourly total; each scenario method gives 512 peaks, the direct
forecast is the daily-maximum output of the model for the trust total. Trust-days are averaged
within a trust, then trusts have equal weight. 95% intervals: 3,999 draws of 14-day date blocks.
"""

import _fig5 as F
import _paper as P
import pandas as pd

METRIC = "peak_coverage80"


def main():
    scores = pd.read_csv(F.COHERENT / "trust_scores.csv")
    scores = scores[scores.metric == METRIC].set_index("method").loc[list(F.TRUST_METHODS)]
    assert scores.group_days.eq(433).all() and scores.groups.eq(12).all()
    frame = pd.DataFrame(
        dict(
            label=list(F.TRUST_METHODS.values()),
            value=scores.change.to_numpy(),
            lo=scores.lo.to_numpy(),
            hi=scores.hi.to_numpy(),
        )
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 80, axis="x")
    F.estimate_rows(ax, frame)
    ax.set(
        xlim=(0, 100),
        xticks=range(0, 101, 20),
        xlabel="Daily trust peaks inside the 80% interval\n(% of trust-days)",
    )
    P.st.style_axis(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.3, right=0.975, top=0.975, bottom=0.2)
    F.full_canvas(fig)
    data = frame.assign(label=frame.label.str.replace("\n", " ")).rename(
        columns={"label": "method", "value": "peak_coverage80_pct"}
    )
    P.save(fig, "fig5e_peak_coverage", data=data.round(4))


if __name__ == "__main__":
    main()
