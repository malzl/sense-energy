"""Figure 5d: coherent trust forecasts against the direct trust forecast, half-hours, one day ahead.

Chronos-3 Large, 12 trusts with two or more sites, 433 trust-days on 69 test dates. Each row is
the trust-level site-scaled CRPS of a coherent method minus that of the direct forecast of the
trust total (6.42%), both from 512 values for each half-hour. Scaled CRPS: for each trust, summed
CRPS over summed import; mean over trusts. 95% intervals: 999 draws of 14-day date blocks.
"""

import _fig5 as F
import _paper as P
import pandas as pd

ROWS = ["bu_independent", "bu_site_days", "bu_shared_day", "mint_shrink"]


def main():
    paired = pd.read_csv(F.COHERENT / "paired.csv")
    paired = paired[(paired.level == "trust") & (paired.reference == "direct")]
    paired = paired.set_index("method").loc[ROWS]
    scores = pd.read_csv(F.COHERENT / "scores.csv").set_index(["level", "method"])
    assert scores.loc[("trust", "direct"), "node_days"] == 433
    frame = pd.DataFrame(
        dict(
            label=[F.TRUST_METHODS[m] for m in ROWS],
            value=paired.change_pp.to_numpy(),
            lo=paired.lo.to_numpy(),
            hi=paired.hi.to_numpy(),
        )
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0, axis="x")
    F.estimate_rows(ax, frame)
    ax.set(
        xlim=(-0.2, 0.2),
        xticks=[-0.2, -0.1, 0, 0.1, 0.2],
        xlabel="Change in trust-level CRPS against\nthe direct forecast (percentage points)",
    )
    P.st.style_axis(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.3, right=0.975, top=0.975, bottom=0.2)
    F.full_canvas(fig)
    data = frame.assign(
        label=frame.label.str.replace("\n", " "),
        trust_crps_pct=[scores.loc[("trust", m), "ncrps"] for m in ROWS],
        direct_trust_crps_pct=scores.loc[("trust", "direct"), "ncrps"],
    ).rename(columns={"label": "method", "value": "crps_change_points"})
    P.save(fig, "fig5d_trust_coherent", data=data.round(4))


if __name__ == "__main__":
    main()
