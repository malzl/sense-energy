"""Figure 4c: how many peak-day events a next-day review warning misses, against how often it warns.

Next-day review warning (warning.py, protocol H8, illustration): an event is a target day on which
a site's largest half-hour import exceeds the 90th percentile of its daily maxima over complete
training days. Test year (1 June 2025 to 8 May 2026), one-day lead (issue 16:30 the day before),
77 sites, target days with all 48 half-hours original (23,467 site-days, 2,260 events; event
rate 9.6%). The forecast probability of an event is read from the 13 forecast quantiles of each
half-hour (daily maximum of identical-rank quantiles, linear between levels); a warning is issued
when it reaches a threshold. One line per model over the thresholds 0.06 to 0.95 (step 0.01):
x, warnings per site-day (%); y, share of events with no warning (%). The threshold 0.05 warns on
every site-day, because the probabilities are confined to 0.05 to 0.95; that point (100%, 0%) is
not drawn (``drawn`` = False in the data file). Dashed vertical line: the matched warning rate
(one warning per expected event, = the event rate), where panel d compares the models.

Colours by role (Figure 2): rules grey, statistical model sky blue, LightGBM bluish green,
Chronos-3 Large blue; within a role the second model is dashed. A model without a one-day forecast
file is absent from ``summary.json`` and from the plot and legend (listed in the data file).
Source: ``P.V2/warning/curves.csv`` and ``summary.json``.
"""

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

X_MAX = 35.0  # % of site-days; above the largest warning rate of any threshold above 0.05


def main():
    summary = F.warning_summary()
    curves = F.warning_curves()
    present = F.warning_models_present()
    rate = 100.0 * summary["event_rate"]
    curves["warnings_pct"] = 100.0 * curves.warning_rate
    curves["missed_pct"] = 100.0 * curves.missed
    curves["drawn"] = ~curves.all_days & curves.model.isin(present)
    assert curves.loc[curves.drawn, "warnings_pct"].max() < X_MAX

    fig, ax = P.st.figure(P.st.SQUARE)
    for key in present:
        part = curves[curves.model.eq(key) & curves.drawn].sort_values("tau")
        ax.plot(
            part.warnings_pct,
            part.missed_pct,
            color=F.wcolor(key),
            ls=F.wstyle(key),
            lw=F.wwidth(key),
            dash_capstyle="butt",
            zorder=3 if key == F.REFERENCE else 2,
        )
    P.st.reference_line(ax, rate, axis="x")
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.grid(True, axis="y", which="major", linewidth=P.st.GRID_LINEWIDTH, alpha=P.st.GRID_ALPHA)
    ax.set_xlabel(F.WARN_LABEL)
    ax.set_ylabel(F.MISSED_LABEL)
    handles, labels = F.line_legend(present)
    P.st.add_bottom_legend(
        ax, handles=handles, labels=labels, lowercase=False, ncol=2, anchor_y=-0.16, bottom=0.36
    )
    fig.subplots_adjust(left=0.15, right=0.97, top=0.975)
    F.pin_width(fig)

    data = curves.assign(name=curves.model.map(F.wname))
    data["matched_warning_rate_pct"] = rate
    missing = [k for k in F.WARNING_ORDER if k not in present]
    extra = pd.DataFrame({"model": missing, "name": [F.wname(k) for k in missing]})
    extra["drawn"] = False
    data = pd.concat([data, extra], ignore_index=True)
    cols = ["model", "name", "tau", "warnings_pct", "missed_pct", "all_days", "drawn"]
    P.save(fig, "fig4c_warning", data=data[[*cols, "matched_warning_rate_pct"]].round(4))
    print(f"event rate {rate:.2f}%; models drawn: {', '.join(F.wname(k) for k in present)}")
    if missing:
        print("not yet in summary.json:", ", ".join(F.wname(k) for k in missing))
    near = curves[curves.drawn].copy()
    near["gap"] = (near.warnings_pct - rate).abs()
    print(
        near.loc[
            near.groupby("model").gap.idxmin(), ["model", "tau", "warnings_pct", "missed_pct"]
        ].round(2)
    )
    assert np.isfinite(rate)


if __name__ == "__main__":
    main()
