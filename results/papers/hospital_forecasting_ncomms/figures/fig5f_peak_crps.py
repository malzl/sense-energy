"""Figure 5f: CRPS of the forecast of the trust's daily peak.

Chronos-3 Large, one day ahead, 12 trusts, 433 trust-days on 69 test dates. CRPS of the peak (the
largest half-hourly total of the trust-day) in % of the summed training-mean half-hourly import of
the trust's sites, so that the one site with a doubled meter does not enter in kWh. Trust-days are
averaged within a trust, then trusts have equal weight. 95% intervals: 3,999 draws of 14-day date
blocks.
"""

import _fig5 as F
import _paper as P
import pandas as pd

METRIC = "peak_ncrps"


def main():
    scores = pd.read_csv(F.COHERENT / "trust_scores.csv")
    kwh = scores[scores.metric == "peak_crps_kwh"].set_index("method").change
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
    F.estimate_rows(ax, frame)
    ax.set(
        xlim=(0, 45),
        xticks=range(0, 46, 10),
        xlabel="CRPS of the daily trust peak\n(% of the trust's mean demand)",
    )
    P.st.style_axis(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.3, right=0.975, top=0.975, bottom=0.2)
    F.full_canvas(fig)
    data = frame.assign(
        label=frame.label.str.replace("\n", " "),
        peak_crps_kwh=kwh.loc[list(F.TRUST_METHODS)].to_numpy(),
    ).rename(columns={"label": "method", "value": "peak_crps_pct"})
    P.save(fig, "fig5f_peak_crps", data=data.round(4))


if __name__ == "__main__":
    main()
