"""Figure 5b: site-scaled CRPS one day ahead by kind of day, for four forecasts.

Special-day study (2026-12-11): 7 bank holidays, 3 days after a bank holiday and 7 days of the
Christmas period (30 sites drawn on each day), and 100 ordinary site-days on 89 days. Site-scaled
CRPS: for each site, the summed CRPS over its site-days of the kind divided by its summed import;
mean over sites. The six-Sunday prior (20 to 26% away from bank holidays) and its quantile average
with Chronos-3 Large are left out of the panel, not out of the data of panel c.
"""

import _fig5 as F
import _paper as P
import numpy as np
import pandas as pd

SHOWN = ["tree_calendar", "chronos2", "uni", "flag"]
LEGEND = {
    "tree_calendar": "LightGBM, meter and calendar",
    "chronos2": "Chronos-2",
    "uni": "Chronos-3 Large",
    "flag": "Chronos-3 Large with flag",
}


def main():
    scores = pd.read_csv(F.CALENDAR / "scores.csv").set_index(["group", "variant"])
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    offsets = np.linspace(-0.27, 0.27, len(SHOWN))
    records = []
    for variant, dx in zip(SHOWN, offsets, strict=True):
        name, color, marker, filled = F.VARIANTS[variant]
        values = [scores.loc[(kind, variant), "crps"] for kind in F.DAY_KINDS]
        ax.plot(
            np.arange(len(F.DAY_KINDS)) + dx,
            values,
            label=LEGEND[variant],
            **F.marker_style(color, marker, filled),
        )
        for kind, value in zip(F.DAY_KINDS, values, strict=True):
            row = scores.loc[(kind, variant)]
            records.append(
                dict(
                    day_kind=kind,
                    forecast=name.replace("\n", " "),
                    site_days=int(row["rows"]),
                    days=int(row["days"]),
                    site_scaled_crps_pct=value,
                )
            )
    ax.set(
        xlim=(-0.5, len(F.DAY_KINDS) - 0.5),
        ylim=(0, 20),
        yticks=range(0, 21, 5),
        ylabel="Site-scaled CRPS (% of site demand)",
    )
    ax.set_xticks(range(len(F.DAY_KINDS)), list(F.DAY_KINDS.values()))
    P.st.style_axis(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    P.st.add_bottom_legend(ax, lowercase=False, ncol=2)
    fig.subplots_adjust(left=0.13, right=0.975, top=0.975, bottom=0.3)
    F.full_canvas(fig)
    P.save(fig, "fig5b_calendar_scores", data=pd.DataFrame(records).round(4))


if __name__ == "__main__":
    main()
