"""Fig. 5b: earlier forecast interval width against later CRPS, one mark per site (77).

Horizontal: each site's mean width of the central 80% interval (10th to 90th percentile) of the
day-ahead Chronos-3 Large forecast with the bank-holiday flag (no temperature; 13 archived levels),
over all 48 predicted half-hours of every eligible ordinary-length day from 1 June 2024 to 30 May
2025, as a percentage of the site's mean half-hour grid demand over 1 June 2023-30 March 2025
(``site_analysis.attach_groups``). Vertical: later mean CRPS of the day-ahead Chronos-3 Large
forecast with calendar and issued temperature (103 levels), 1 June 2025-8 May 2026, same scale as
a. Service colours and shapes (``_nature.GROUP3``). Log scales on both axes. No fitted line.
"""

import pandas as pd
from _fig5 import (
    AX_H,
    AX_Y,
    CRPS_LABEL,
    CRPS_LIM,
    CRPS_TICKS,
    HALF,
    KEY_Y,
    ROW1_H,
    SERVICE,
    SITES,
    WIDTH_LABEL,
    F,
    N,
    axes_mm,
    figure,
    key,
    log_axis,
    points,
)
from scipy.stats import spearmanr

NAME = "fig5b_width"
AX = dict(x=13.0, w=65.5)


def style(group):
    m = N.GROUP3_MARKER[group]
    return dict(
        marker=m, ms=F.marker_size(m), mfc=N.GROUP3[group], mec="white", mew=N.LINE_MARKER_EDGE
    )


def main():
    d = points()
    rho = spearmanr(d.earlier_width, d.crps)[0]
    check = pd.read_csv(SITES / "width_check.csv").set_index(["model", "scaling"]).rho
    assert abs(rho - check[("large_c32768_temp_103", "fixed")]) < 1e-6 and round(rho, 2) == 0.90
    thirds = d.groupby("forecast_width").crps.mean().round(2).to_dict()
    assert thirds == {"Narrower": 3.51, "Intermediate": 7.73, "Wider": 12.54}, thirds
    print(f"Spearman earlier width vs later CRPS {rho:.3f}; thirds {thirds}")
    print(
        "same earlier width, later CRPS of the holiday model itself:",
        round(check[("large_c32768_flag", "fixed")], 3),
    )

    fig = figure(HALF, ROW1_H)
    ax = axes_mm(fig, AX["x"], AX_Y, AX["w"], AX_H)
    N.style_axis(ax)
    # Draw the largest group first so the fewer acute marks stay on top.
    for service in ["Other clinical", "Other inpatient", "Acute"]:
        s = d[d.service == service]
        ax.plot(
            s.earlier_width, s.crps, ls="none", clip_on=False, zorder=3, **style(SERVICE[service])
        )
    log_axis(ax, "x", (6.5, 140), [10, 20, 50, 100])
    log_axis(ax, "y", CRPS_LIM, CRPS_TICKS)
    ax.set_xlabel(WIDTH_LABEL)
    ax.set_ylabel(CRPS_LABEL)
    key(fig, AX["x"] - 1.0, KEY_Y, [(style(g), g) for g in N.GROUP3_ORDER])

    out = d[["service", "earlier_width", "crps"]].rename(
        columns={"earlier_width": "earlier_width_pct_of_mean", "crps": "crps_pct_of_mean"}
    )
    out = out.round({"earlier_width_pct_of_mean": 1, "crps_pct_of_mean": 2}).sort_values(
        ["service", "earlier_width_pct_of_mean"]
    )
    N.save(fig, NAME, data=out)


if __name__ == "__main__":
    main()
