"""Fig. 4d: quantile reliability one day ahead for the four forecasts of a.

For each of the 13 archived quantile levels (5 to 95 %), the share of the 1,199,016 scored
half-hours at or below the forecast quantile minus the level, in percentage points (positive: the
quantile lies too high), pooled over half-hours as in the draft's panel and the central 80 %
coverage of Table 1. Dashed grey line: agreement (zero). Colours as in a; Chronos-3 Large drawn
heavier; the weighted mean over eight weeks dash-dot (its grey matches LightGBM's green in
greyscale); one key under the panel.

Also written (``out/fig4d_reliability_data.csv``): the equal-site share with its 95 % interval and
the pooled share's block-bootstrap interval (3,999 resamples of common 14-day blocks), not drawn;
and ``out/fig4d_coverage_width.csv`` for the benchmark table: central 80 % coverage pooled and
equal-site, mean width in kWh (pooled) and in percent of each site's mean (equal-site).
"""

import _fig4 as F4
import numpy as np
import pandas as pd
from _fig4 import N
from matplotlib.lines import Line2D

NAME = "fig4d_reliability"
LEAD = 1
TICKS = (5, 25, 50, 75, 95)


def pooled_ci(key: str, level: float) -> tuple[float, float]:
    s, n, _ = F4.matrix(LEAD, key, "below", level)
    w = F4.weights(len(s))
    boot = 100 * (w @ s).sum(1) / (w @ n).sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi)


RULE_DASH = (
    0,
    (4.0, 1.3, 1.0, 1.3),
)  # dash-dot: the reference rule; its grey matches the green in greyscale


def line(key: str) -> dict:
    main = key == F4.REFERENCE
    ls = RULE_DASH if key == "weekly_analogue" else "-"
    return dict(
        color=F4.COLOUR[key],
        ls=ls,
        lw=N.LW["primary" if main else "secondary"],
        zorder=4 if main else 3,
    )


def main():
    common, _ = F4._v2()
    rows = []
    for key in F4.A_MODELS:
        for level in common.LEVELS:
            share = F4.pooled_share(LEAD, key, "below", level)
            lo, hi = pooled_ci(key, level)
            site = F4.mean_ci(LEAD, key, "below", level)
            rows.append(dict(
                model=key, name=F4.NAME[key], level=level, nominal_pct=100 * level, share_pct=share,
                deviation=share - 100 * level, dev_lo=lo - 100 * level, dev_hi=hi - 100 * level,
                share_equal_site_pct=site["mean"], dev_equal_site=site["mean"] - 100 * level,
                dev_equal_site_lo=site["lo"] - 100 * level, dev_equal_site_hi=site["hi"] - 100 * level,
            ))  # fmt: skip
    d = pd.DataFrame(rows)
    slots = int(
        F4.sums(LEAD)
        .query("statistic == 'below'")
        .groupby(["model", "level"])
        .n.sum()
        .unique()
        .item()
    )
    assert slots == 1_199_016
    assert d.deviation.abs().max() < 4.5

    fig, ax = F4.row_panel()
    N.style_axis(ax)
    N.reference(ax, y=0.0)
    for key in F4.A_MODELS:
        part = d[d.model.eq(key)].sort_values("level")
        ax.plot(part.nominal_pct, part.deviation, solid_capstyle="round", **line(key))
    ax.set_xlim(0, 100)
    ax.set_xticks(TICKS)
    ax.set_ylim(-4.5, 4.5)
    ax.set_yticks(
        np.arange(-4, 5, 2), [f"{t:g}".replace("-", "\u2212") for t in np.arange(-4, 5, 2)]
    )
    ax.set_xlabel(F4.LABELS["quantile_level"])
    ax.set_ylabel(F4.LABELS["excess"].replace(" (", "\n("))
    handles = [
        Line2D([], [], **{k: v for k, v in line(key).items() if k != "zorder"})
        for key in F4.A_MODELS
    ]
    legend = N.legend_below(fig, handles, [F4.NAME[k] for k in F4.A_MODELS], ncol=1, align="left")
    F4.fits(fig, legend)
    F4.save(fig, NAME, d.assign(slots=slots))

    cov = []
    for key in F4.A_MODELS:
        site = F4.mean_ci(LEAD, key, "inside80")
        width = F4.mean_ci(LEAD, key, "width80_scaled")
        cov.append(dict(
            model=key, name=F4.NAME[key], lead=LEAD, coverage80_pooled_pct=F4.pooled_share(LEAD, key, "inside80"),
            coverage80_equal_site_pct=site["mean"], coverage80_equal_site_lo=site["lo"],
            coverage80_equal_site_hi=site["hi"], width80_pooled_kwh=F4.pooled_share(LEAD, key, "width80_kwh") / 100,
            width80_equal_site_pct_of_mean=width["mean"], width80_equal_site_lo=width["lo"],
            width80_equal_site_hi=width["hi"], slots=slots,
        ))  # fmt: skip
    cov = pd.DataFrame(cov)
    cov.to_csv(N.OUT / "fig4d_coverage_width.csv", index=False)
    print(cov.round(2).to_string())


if __name__ == "__main__":
    main()
