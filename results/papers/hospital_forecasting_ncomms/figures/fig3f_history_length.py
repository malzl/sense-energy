"""Figure 3f: site-scaled CRPS at 14 days against the number of past half-hours read.

Each foundation model was run with two lengths of history: 672 half-hours (14 days) and its
longest: 8,192 for Chronos-2, 32,768 for Timestral and Chronos-3 Base and Large, and all the
available history of the site for T0-gamma (37,567 to 59,215 half-hours at this lead, drawn at the
median, 49,761; from the run record of the archive). Scores from the scorecard, same 239,703
readings. No other length was run on the full test schedule.
"""

import json

import _fig3 as F
import _paper as P
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

LEAD = 14
# model of the paper -> (scorecard key of the short run, half-hours of the long run)
RUNS = {
    "chronos2_c8192": ("chronos2_c672", 8192),
    "t0gamma_all_history": ("t0gamma_c672", None),
    "timestral_c32768": ("timestral_c672", 32768),
    "chronos3_c32768": ("chronos3_c672", 32768),
    "large_c32768": ("large_c672", 32768),
}


def main():
    scores = P.scores().query("lead == @LEAD").set_index("model")
    assert scores.rows.eq(239703).all()
    run = json.loads(
        (P.STUDY / f"chronos3/rival_endpoints/d{LEAD:02d}/t0gamma_all_history.json").read_text()
    )
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    blue = P.ROLE_COLORS["foundation"]
    records = []
    for model, (short, steps) in RUNS.items():
        lo = hi = steps = steps or int(run["steps_median"])
        if model == "t0gamma_all_history":
            lo, hi = run["steps_min"], run["steps_max"]
        x, y = [672, steps], [scores.site_ncrps[short], scores.site_ncrps[model]]
        ax.plot(
            x,
            y,
            color=blue,
            marker=P.MODELS[model][2],
            lw=P.st.LINEWIDTH["secondary"],
            markerfacecolor="white" if model == "chronos3_c32768" else blue,
            markeredgecolor=blue,
            label=P.MODELS[model][0],
            zorder=3 if model == "chronos3_c32768" else 2,
        )
        records.append(
            dict(
                model=P.MODELS[model][0],
                lead_days=LEAD,
                past_half_hours=672,
                past_half_hours_min=672,
                past_half_hours_max=672,
                site_scaled_crps_pct=y[0],
                coverage80_pct=scores.coverage80[short],
            )
        )
        records.append(
            dict(
                model=P.MODELS[model][0],
                lead_days=LEAD,
                past_half_hours=steps,
                past_half_hours_min=lo,
                past_half_hours_max=hi,
                site_scaled_crps_pct=y[1],
                coverage80_pct=scores.coverage80[model],
            )
        )
    ax.set_xscale("log")
    ax.set(
        xlim=(480, 70000), ylim=(11, 15), xlabel="Past half-hours read by the model", ylabel=F.LABEL
    )
    ax.xaxis.set_major_locator(FixedLocator([672, 8192, 32768]))
    ax.set_xticklabels(["672", "8,192", "32,768"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(11, 16))
    P.st.style_axis(ax, grid="y")
    P.st.add_bottom_legend(ax, lowercase=False, ncol=3, anchor_y=-0.2, bottom=0.31)
    fig.subplots_adjust(left=0.125, right=0.975, top=0.975)
    P.save(fig, "fig3f_history_length", data=pd.DataFrame(records).round(4))


if __name__ == "__main__":
    main()
