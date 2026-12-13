"""Plot real-panel demand response estimates and the visitation timing check."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mobility_demand_panel import DEST

OUT = DEST / "econml"


def marks(ax, df, y, color, marker, label):
    ax.hlines(y, df.lo, df.hi, lw=1.5, color=color)
    ax.scatter(df.change_pct, y, s=32, color=color, marker=marker, label=label, zorder=3)


def run():
    d = pd.read_csv(OUT / "estimates.csv").query("level == 'sample'")
    terms = ["cold", "hot", "log_visits", "log_flow"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.45, 1]})
    y = np.arange(4)
    for method, shift, color, shape in [
        ("LinearDML", -0.20, "#175d75", "o"),
        ("CausalForestDML", 0, "#ba5b28", "D"),
    ]:
        s = d[(d.outcome == "same_day") & (d.estimator == method)].set_index("treatment").loc[terms]
        marks(a, s, y + shift, color, shape, method)
    marks(
        a,
        d[d.estimator.eq("DML_date_FE")].set_index("treatment").loc[terms],
        y + 0.20,
        "#65705d",
        "s",
        "DML with date fixed effects",
    )
    a.set_yticks(
        y,
        ["1°C colder below 12°C", "1°C hotter above 18°C", "10% more visits¹", "10% more traffic¹"],
    )
    a.set_title("Weather and activity gradients", loc="left", fontweight="bold")
    a.set_ylim(3.6, -0.55)
    outcomes = ["same_day", "previous_day_placebo"]
    for method, shift, color, shape, legend in [
        ("DRLearner", -0.12, "#ba5b28", "D", "DRLearner"),
        ("AIPW", 0.12, "#175d75", "o", "Site-average AIPW"),
    ]:
        s = d[d.estimator == method].set_index("outcome").loc[outcomes]
        marks(b, s, np.array([0, 1]) + shift, color, shape, legend)
    b.set_ylim(1.55, -0.55)
    b.set_yticks([0, 1], ["Same day", "Previous day\n(placebo)"])
    b.set_title("Busy visitation days²", loc="left", fontweight="bold")
    for ax in (a, b):
        ax.axvline(0, lw=0.8, color="#383f45", linestyle="--")
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Adjusted change in grid import relative to forecast (%)")
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0, -0.25),
            frameon=False,
            fontsize=8.5,
            ncol=2,
            columnspacing=0.8,
            handletextpad=0.3,
        )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.35, top=0.86, wspace=0.38)
    fig.text(
        0.035,
        0.075,
        "Whiskers show conditional 95% intervals from synchronized 14-day date blocks. Forest and DRLearner diamonds are point estimates.",
    )
    fig.text(
        0.035,
        0.02,
        "¹ Continuous activity contrasts apply to (1 + count).    ² At least a 20% rise in (1 + visits) from the same weekday one week earlier.",
    )
    fig.savefig(OUT / "observational_results.pdf", bbox_inches="tight")
    fig.savefig(OUT / "observational_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
