"""Fig. 6b: weekend reduction in daytime demand against the holiday gain, two samples.

One mark per site (77 in each facet), in the service-group colours and shapes of ``_nature``:
x, the site's mean weekend reduction in daytime grid demand over the 12 weeks before each
holiday forecast (1 - weekend/weekday mean, 08:00-18:00, holidays excluded, at least 40 weekend
and 100 weekday readings; ``advance.contrast``); y, the site's mean gain from the holiday
calendar on those holidays (history only minus calendar, percentage points; positive favours
the calendar). Each site contributes several holidays (21-29 in the left facet, 1-7 in the
right), so a mark is a mean of repeated observations of one site.

Left facet: all 29 holidays, the descriptive estimate (case-weighted line over 2,140 site-days,
3.21 points per 10 percentage points). Right facet: the 7 test holidays only (515 site-days).
Lines are drawn over the range of the site means. Intervals for the slopes (holiday periods
resampled; sites resampled with all their holidays) are in ``data/fig6b_fits.csv``.
"""

import numpy as np
import pandas as pd
from _fig6 import DATA, FIT_LINE, GAIN, HALF, TEXT, WEEKEND, F, N, axes_mm, canvas, figure
from matplotlib.lines import Line2D

NAME = "fig6b_weekend"
HEIGHT = 60.0
LEFT, WIDTH, SEP, Y0, H = 13.0, 30.5, 4.0, 17.0, 36.0
FACETS = [("29 holidays", "All 29 holidays"), ("7 test holidays", "7 test holidays")]
XLIM, YLIM = (-5.0, 90.0), (-5.0, 47.0)


def main():
    s = pd.read_csv(DATA / "fig6b_sites.csv")
    f = pd.read_csv(DATA / "fig6b_fits.csv").set_index("sample")
    assert s.groupby("sample").size().to_dict() == {"29 holidays": 77, "7 test holidays": 77}
    assert s.weekend_reduction_pct.between(*XLIM).all() and s.gain.between(*YLIM).all()

    fig = figure(HALF, HEIGHT)
    cv = canvas(fig)
    axes = []
    for k, (sample, name) in enumerate(FACETS):
        ax = axes_mm(fig, LEFT + k * (WIDTH + SEP), Y0, WIDTH, H)
        axes.append(ax)
        part = s[s["sample"].eq(sample)]
        N.reference(ax, y=0.0)
        r = f.loc[sample]
        x0, x1 = part.weekend_reduction_pct.min(), part.weekend_reduction_pct.max()
        slope = r.slope_per_10_points / 10  # points per percentage point
        ax.plot([x0, x1], [r.intercept + slope * x0, r.intercept + slope * x1], color=FIT_LINE,
                lw=N.LW["secondary"], solid_capstyle="butt", zorder=2)  # fmt: skip
        for group in N.GROUP3_ORDER:
            g = part[part.group.eq(group)]
            m = N.GROUP3_MARKER[group]
            ax.plot(g.weekend_reduction_pct, g.gain, ls="none", marker=m, ms=F.marker_size(m) * 0.82,
                    mfc=N.GROUP3[group], mec="white", mew=0.3, zorder=3)  # fmt: skip
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks([0, 40, 80])
        ax.set_yticks([0, 10, 20, 30, 40])
        if k:
            ax.tick_params(axis="y", labelleft=False)
        F.text(
            cv, LEFT + k * (WIDTH + SEP) + WIDTH / 2, Y0 + H + 2.4, name, ha="center", va="center"
        )
        assert np.isclose(r.slope_per_10_points, 3.2095, atol=5e-4) or k == 1
    axes[0].set_ylabel(GAIN)
    F.text(cv, LEFT + WIDTH + SEP / 2, Y0 - 8.2, WEEKEND, size=F.LABEL, ha="center", va="center")

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=N.GROUP3_MARKER[g],
            ms=F.marker_size(N.GROUP3_MARKER[g]) * 0.82,
            mfc=N.GROUP3[g],
            mec="white",
            mew=0.3,
        )  # fmt: skip
        for g in N.GROUP3_ORDER
    ]
    fig.legend(handles, N.GROUP3_ORDER, loc="lower center", bbox_to_anchor=((LEFT + WIDTH + SEP / 2) / HALF, 0.6 / HEIGHT),
               bbox_transform=fig.transFigure, frameon=False, ncol=3, handletextpad=0.3, columnspacing=1.2,
               borderaxespad=0, fontsize=TEXT)  # fmt: skip

    lines = f.reset_index()[
        ["sample", "slope_per_10_points", "intercept", "site_days", "sites", "dates"]
    ]
    N.save(
        fig,
        NAME,
        data=pd.concat(
            [s.assign(part="site means"), lines.assign(part="fitted line")], ignore_index=True
        ),
    )


if __name__ == "__main__":
    main()
