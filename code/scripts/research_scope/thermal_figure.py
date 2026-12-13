"""Publication figure for thermal exposure accuracy and paired electricity forecasts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sense_energy.config import REPORTS_DIR

OUT = REPORTS_DIR / "thermal_weather"


def main():
    exp = pd.read_csv(OUT / "exposure_validation.csv").query("year == 2025")
    daily = pd.read_csv(OUT / "daily_scores.csv").query("group == 'Inpatient hospitals'")
    native = pd.read_csv(OUT / "foundation_degree_minus_base.csv").query(
        "scope == 'all' and metric == 'site_nmae_pct'"
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.5), gridspec_kw={"width_ratios": [1, 1.55]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.23, wspace=0.68)
    for k, (method, label, color) in enumerate(
        [
            ("daily_mean", "Daily mean", "#af7454"),
            ("control_path", "Forecast path", "#20736e"),
            ("member_paths", "Ensemble paths", "#354b69"),
        ]
    ):
        e = exp.set_index(["method", "exposure"]).loc[method]
        a.bar(
            np.array([0, 1]) + (k - 1) * 0.23,
            e.loc[["hdd15_5", "cdd18"], "mean_site_mae"],
            width=0.22,
            label=label,
            color=color,
        )
    a.set_xticks([0, 1], ["Heating\n15.5°C base", "Cooling\n18°C base"])
    a.set_ylabel("Mean absolute error (degree-days)")
    a.set_title("Weather exposure", loc="left", fontweight="bold")
    a.legend(frameon=False, fontsize=8)
    data = []
    for year in (2024, 2025):
        d = daily.query("year == @year and model == 'path_degrees' and reference == 'estate'").iloc[
            0
        ]
        data.append((f"Daily correction · {year}", d.delta_pp, d.lo, d.hi, "#20736e"))
    for key, label in [
        ("chronos2", "Chronos-2"),
        ("t0gamma", "T0-gamma"),
        ("timestral", "Timestral"),
    ]:
        r = native[native.family.eq(key)].iloc[0]
        data.append((label, r.difference, r.lo, r.hi, "#354b69"))
    for i, (_, point, lo, hi, color) in enumerate(data):
        b.hlines(i, lo, hi, color=color, lw=1.7)
        b.scatter(point, i, s=32, color=color, zorder=3)
    b.axvline(0, ls="--", lw=0.9, color=".4")
    b.set_yticks(range(len(data)), [v[0] for v in data])
    b.set_ylim(len(data) - 0.5, -0.5)
    b.set_xlabel("Change in normalized MAE (percentage points)")
    b.set_title("Electricity forecast error", loc="left", fontweight="bold")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.07,
        0.065,
        "Weather exposure errors compare 2025 issued forecasts with site-matched station observations. Lower values are better.",
        fontsize=9,
    )
    fig.text(
        0.07,
        0.022,
        "Electricity error changes use matched cases. Whiskers give 95% intervals from date blocks for daily and trusts for half-hourly models.",
        fontsize=8.5,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"thermal_results.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
