"""Fig. 4c: LightGBM refitted every 28 days minus Chronos-3 Large at each of the 77 sites, one day ahead.

Paired difference in site-normalised CRPS (percentage points; positive favours Chronos-3 Large with
meter readings alone, whose line is the zero line, as in b), on b's inverse hyperbolic sine axis.
First column: all 77 sites, violin with median tick, the equal-site mean (white diamond) and its
paired 95 % interval (3,999 resamples of common 14-day blocks). Then one column per service group,
points in the group colours and shapes used throughout (``N.GROUP3``, ``N.GROUP3_MARKER``) with a
median tick; the column names on the axis replace a key. The refitted LightGBM replaces the single
fit of the draft's panel; the pair is the one in a and in the text (9.58 % against 8.60 %).

Checked (``fig4_scores``): mean, interval, 25 blocks, 3,999 draws and 77 of 77 sites with lower CRPS
for Chronos-3 Large against the published paired tables.
"""

import _fig4 as F4
import numpy as np
import pandas as pd
from _fig4 import B, N

NAME = "fig4c_sites"
LEAD = 1
COLUMNS = ["all sites", *N.GROUP3_ORDER]
TICKS = ["all sites", "acute", "other\ninpatient", "other\nclinical"]
SITE_MARKER = 2.5  # points; 40 sites in one column
JITTER = 0.22  # half-width of the point cloud (column units)


def main():
    s, site = F4.paired(LEAD, F4.C_MODEL, F4.REFERENCE)
    assert s["sites"] == 77 and s["sites_b_better"] == 77 and s["draws"] == F4.DRAWS
    site["group"] = site.j.map(F4.site_groups())
    assert site.group.isin(N.GROUP3_ORDER).all()
    v = site.change.to_numpy()
    assert F4.DIFF_LIMITS[0] < v.min() and v.max() < F4.DIFF_LIMITS[1]

    fig, ax = F4.row_panel()
    N.style_axis(ax, grid="y")
    ax.axhline(0.0, **B.REFERENCE_MODEL_LINE)
    N.distribution(
        ax, 0, B.transform(v), N.SECONDARY, width=0.62, points=False, mean=float(B.transform(s["mean"])),
        ci=tuple(B.transform([s["lo"], s["hi"]])),
    )  # fmt: skip
    rng = np.random.default_rng(7)
    rows = [dict(column="all sites", statistic="mean", change=s["mean"], lo=s["lo"], hi=s["hi"], sites=77,
                 sites_reference_better=s["sites_b_better"], draws=s["draws"], blocks=s["blocks"])]  # fmt: skip
    rows.append(dict(column="all sites", statistic="median", change=float(np.median(v)), sites=77))
    for i, group in enumerate(N.GROUP3_ORDER, start=1):
        g = np.sort(site.loc[site.group.eq(group), "change"].to_numpy())
        marker = N.GROUP3_MARKER[group]
        x = i + rng.uniform(-JITTER, JITTER, len(g))
        ax.plot(
            x, B.transform(g), ls="none", marker=marker, ms=SITE_MARKER * N.MARKER_SCALE[marker],
            mfc=N.GROUP3[group], mec="white", mew=0.3, alpha=0.9, zorder=3,
        )  # fmt: skip
        med = float(np.median(g))
        ax.plot(
            [i - 0.3, i + 0.3],
            [B.transform(med)] * 2,
            color=N.OBSERVED,
            lw=N.LW["secondary"],
            zorder=4,
        )
        rows.append(dict(column=group, statistic="median", change=med, sites=len(g)))
        rows.extend(
            dict(column=group, statistic="site", rank=r + 1, change=x_) for r, x_ in enumerate(g)
        )
    ax.set_xticks(range(len(COLUMNS)), TICKS)
    ax.set_xlim(-0.55, len(COLUMNS) - 0.45)
    ax.tick_params(axis="x", length=0)
    F4.diff_axis(ax)
    data = pd.DataFrame(rows).assign(
        lead=LEAD, model=F4.NAME[F4.C_MODEL], reference=F4.NAME[F4.REFERENCE]
    )
    data["y_drawn"] = B.transform(data.change)
    F4.save(fig, NAME, data)
    print(data[data.statistic.ne("site")].round(3).to_string())


if __name__ == "__main__":
    main()
