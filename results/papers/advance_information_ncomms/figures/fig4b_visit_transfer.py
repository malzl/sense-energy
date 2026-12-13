"""Figure 4b: lagged visit counts make the forecast slightly worse at trusts left out of fitting.

2024 visit cohort (31 sites, 15 trusts; test 1 November to 31 December 2024, 61 dates, 87,204
original half-hours; one-day lead, issue 16:30). For each trust in turn, a pooled LightGBM
quantile model is fitted on the other 14 trusts (training 1 April to 29 September 2024, early
stopping on October) and scored at the held-out trust. Baseline inputs: the trust's own recent
meter readings, calendar and issued temperature; arms add log(1 + visit count) of the latest
complete day and the same weekday a week earlier (D-2 and D-7; "visits"), the same seven days
older (D-9 and D-14; "visits one week older"), or each lag minus the median of its four preceding
same weekdays ("visit deviations"). WIS in % of the site's mean import over the training months;
a trust's value is the mean over its sites.

Grey points: change in the held-out trust's WIS (arm minus baseline, percentage points; positive =
worse with visits), one per trust and arm; a trust sits at the same horizontal offset in every
arm. Black point and bar: equal-trust mean change with a 95% percentile interval from a bootstrap
over the 15 trusts (3,999 draws, seed 413; one interval type for all three arms). The audit's
moving-block bootstrap over dates exists for the visits arm only; it is repeated on every row of
the data file and in the caption. Dashed line: no change.

Source: ``P.V2/visits/by_trust.csv`` (visits_by_trust.py, a rerun of the audit's
visit_transfer.py that keeps each held-out trust); the equal-trust means are asserted equal to the
audit's ``visit_transfer.csv``. Trusts carry an anonymous index (``_fig4.visits_by_trust``).
"""

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

SPREAD = 0.22  # half-width of the trust points around an arm's position
MEAN_OFFSET = 0.36  # the equal-trust mean sits to the right of the trust points


def table() -> pd.DataFrame:
    t = F.visits_by_trust("wis")
    ref = F.visit_aggregates()
    blocks = F.visit_blocks()
    n = t.trust.nunique()
    rows = []
    for k, (arm, label) in enumerate(F.VISIT_ARMS.items()):
        part = t[t.arm.eq(arm)].sort_values("trust")
        assert len(part) == n
        mean = part.change.mean()
        np.testing.assert_allclose(mean, ref.loc[arm, "delta_trust"], rtol=1e-3, atol=1e-4)
        lo, hi = F.trust_bootstrap(part.change)
        offsets = SPREAD * (2.0 * (part.trust - 1) / (n - 1) - 1.0)
        for r, dx in zip(part.itertuples(), offsets, strict=True):
            rows.append(
                dict(
                    kind="trust",
                    arm=arm,
                    name=label.replace("\n", " "),
                    x=k + dx,
                    trust=r.trust,
                    sites=r.sites,
                    wis=r.loss,
                    change=r.change,
                )
            )
        rows.append(
            dict(
                kind="mean over trusts",
                arm=arm,
                name=label.replace("\n", " "),
                x=k + MEAN_OFFSET,
                trust=np.nan,
                sites=int(part.sites.sum()),
                wis=part.loss.mean(),
                change=mean,
                lo=lo,
                hi=hi,
                trusts_worse=int((part.change > 0).sum()),
                trusts=n,
                median=part.change.median(),
                audit_delta_trust=ref.loc[arm, "delta_trust"],
                interval="bootstrap over the 15 held-out trusts, 3,999 draws, 95% percentile",
            )
        )
    d = pd.DataFrame(rows)
    d["trust"] = d.trust.astype("Int64")
    for block, r in blocks.iterrows():
        d[f"visits_arm_block{block}_lo"] = r.lo
        d[f"visits_arm_block{block}_hi"] = r.hi
    return d


def main():
    data = table()
    trusts = data[data.kind.eq("trust")]
    means = data[data.kind.eq("mean over trusts")]
    grey, black = P.st.SPAGHETTI, P.st.COLORS["black"]
    size = P.st.MARKER_SIZE

    fig, ax = P.st.figure(P.st.SQUARE)
    ax.scatter(
        trusts.x,
        trusts.change,
        s=size**2,
        facecolor=grey,
        edgecolor="white",
        linewidth=0.4,
        zorder=2,
    )
    mean_bar = ax.errorbar(
        means.x,
        means.change,
        yerr=[means.change - means.lo, means.hi - means.change],
        fmt="o",
        ms=size,
        mfc=black,
        mec=black,
        mew=P.st.MARKER_EDGE,
        ecolor=black,
        elinewidth=P.st.LINEWIDTH["secondary"],
        capsize=0,
        zorder=3,
    )
    P.st.reference_line(ax, 0.0)
    ax.set_xticks(np.arange(len(F.VISIT_ARMS)) + (MEAN_OFFSET - SPREAD) / 2, F.VISIT_ARMS.values())
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, len(F.VISIT_ARMS) - 1 + MEAN_OFFSET + 0.2)
    span = max(abs(trusts.change).max(), abs(means.hi).max())
    step = 0.1 if span < 0.6 else 0.2
    pad = 0.03  # keeps a marker at the edge whole
    top = step * np.ceil((max(trusts.change.max(), means.hi.max()) + pad) / step)
    low = min(trusts.change.min(), means.lo.min(), 0.0) - pad
    ticks = np.arange(step * np.ceil(low / step), top + step / 2, step)
    ax.set_ylim(low, top)
    ax.set_yticks(ticks)
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_ylabel(F.VISIT_LABEL)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=size, mfc=grey, mec="white"),
        mean_bar,  # point with a vertical bar, as drawn
    ]
    labels = ["held-out trust", "mean over trusts, 95% interval"]
    # Axes bottom and top as panel a, so that the two panels of the row align.
    P.st.add_bottom_legend(ax, handles=handles, labels=labels, ncol=2, bottom=0.27)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.975)
    F.pin_width(fig)
    P.save(fig, "fig4b_visit_transfer", data=data.round(5))
    cols = ["name", "change", "lo", "hi", "trusts_worse", "median"]
    print(means[cols].round(3).to_string(index=False))
    print(f"trust changes range {trusts.change.min():.3f} to {trusts.change.max():.3f}")


if __name__ == "__main__":
    main()
