"""Figure 3d: CRPS skill against weekly persistence at the five leads, seven models.

Skill = 100 x (1 - site-scaled CRPS of the model / site-scaled CRPS of weekly persistence), both
from the scorecard on the same 239,703 readings (77 sites, 69 dates). Zero is weekly persistence
(dashed line). Colour by role, marker of the model; where two models share colour and marker, the
simpler one is dashed with open markers (the specification allows a line style where colour cannot
separate two series).
"""

import _fig3 as F
import _paper as P
import pandas as pd

REFERENCE = "weekly_persistence"
# model -> (line style, filled marker); the paper's order.
SHOWN = {
    "seasonal_ema": ("-", True),
    "seasonal_sarima": ("--", False),
    "lear": ("--", False),
    "lgb_q_calendar": ("-", True),
    "chronos2_c8192": ("-", True),
    "timestral_c32768": ("-", True),
    "large_c32768": ("-", True),
}


def main():
    table = F.scorecard().pivot(index="lead", columns="model", values="site_ncrps").loc[P.LEADS]
    skill = 100 * (1 - table.div(table[REFERENCE], axis=0))
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    records = []
    for model, (line, filled) in SHOWN.items():
        c = F.color(model)
        ax.plot(
            P.LEADS,
            skill[model],
            color=c,
            ls=line,
            marker=P.MODELS[model][2],
            markerfacecolor=c if filled else "white",
            markeredgecolor=c,
            lw=P.st.LINEWIDTH["secondary"],
            label=F.legend_name(model),
        )
        records.append(
            pd.DataFrame(
                {
                    "model": P.MODELS[model][0],
                    "lead_days": P.LEADS,
                    "site_scaled_crps_pct": table[model].to_numpy(),
                    "weekly_persistence_site_scaled_crps_pct": table[REFERENCE].to_numpy(),
                    "crps_skill_pct": skill[model].to_numpy(),
                }
            )
        )
    ax.set(
        xlim=(0.4, 14.6),
        ylim=(-5, 50),
        xlabel="Lead (days)",
        ylabel="CRPS skill against\nweekly persistence (%)",
    )
    ax.set_xticks(P.LEADS)
    ax.set_yticks(range(0, 51, 10))
    P.st.style_axis(ax, grid="y")
    P.st.add_bottom_legend(ax, lowercase=False, ncol=2, anchor_y=-0.17, bottom=0.37)
    fig.subplots_adjust(left=0.16, right=0.975, top=0.975)
    P.save(fig, "fig3d_skill_by_lead", data=pd.concat(records, ignore_index=True).round(4))


if __name__ == "__main__":
    main()
