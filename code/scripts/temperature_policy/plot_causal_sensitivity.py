"""Generate Paper 2 Causal Sensitivity Bounds Figure (fig_p2_causal_sensitivity).

3-panel publication figure (PDF + 600 DPI PNG + _data.csv sidecar; zero site codes):
  (a) Sharp Marginal Sensitivity Model (Tan / Dorn-Guo) bounds [ATT_lo(Gamma), ATT_hi(Gamma)]
      for Entropy-Balanced Doubly-Robust (exact mean SMD = 0.0001) National ERIC Heat-Pump Retrofits
      (Gas, Electricity, 2030 CO2) across Gamma in [1.0, 3.0], with sampling 95% trust-cluster CI
      explicitly distinguished from confounding sensitivity bounds and observed confounder shading.
  (b) Breakdown Strength Gamma* (Entropy-Balanced DR vs. AIPW markers) vs. Real Observed NHS Confounders
      (leave-one-group-out Gamma_obs: mean & p90 odds-ratio shifts for Floor Area, Region, Gas/Elec Ratio,
      Intensity, Build Year).
  (c) Two-Sided Contrast Jesson et al. (2022) Continuous-Treatment Gamma-Sensitivity Bounds (shifting
      BOTH target temperature bin and 15 C reference bin) on Controlled Inpatient & Outpatient Curves,
      explicitly separating sampling 95% CIs from unobserved-confounding sensitivity bands (Gamma = 1.5, 2.0).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sense_energy.config import PROJECT_ROOT

P2_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
FIG_DIR = PROJECT_ROOT / "code" / "reports" / "figures" / "temperature_policy"

PAL = {
    "gas": "#0072B2",
    "elec": "#D55E00",
    "co2": "#009E73",
    "obs": "#6B7280",
    "inp": "#0072B2",
    "out": "#D55E00",
    "dark": "#111827",
}


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )

    eb_msm = pd.read_csv(P2_DIR / "eric_eb_msm_sensitivity_bounds.csv")
    eb_bal = pd.read_csv(P2_DIR / "eric_balance_sensitivity.csv")
    obs = pd.read_csv(P2_DIR / "observed_confounder_benchmark.csv")
    jes = pd.read_csv(P2_DIR / "continuous_jesson_sensitivity.csv")  # noqa: F841
    jbrk = pd.read_csv(P2_DIR / "jesson_contrast_breakdown.csv")  # noqa: F841
    summ = json.loads((P2_DIR / "sensitivity_summary.json").read_text())
    aipw_brk = {r["effect"]: r for r in summ["eric_msm_breakdown"]}

    eb_dr_rows = eb_bal[eb_bal["estimator"].str.startswith("Entropy-Balanced DR")].set_index(
        "outcome"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    plt.subplots_adjust(wspace=0.38)

    # ------------------------------------------------------------------ #
    # (a) Sharp MSM (Tan / Dorn-Guo) under Exact Entropy-Balanced DR
    # ------------------------------------------------------------------ #
    ax = axes[0]
    ax.axhline(0, color=PAL["dark"], lw=1.0, ls="--")

    g_gia_mean = float(
        obs.loc[obs["confounder_group"].str.contains("Floor area"), "mean_gamma_obs"].iloc[0]
    )
    ax.axvspan(
        1.0,
        g_gia_mean,
        color="#E5E7EB",
        alpha=0.58,
        label=f"Strongest observed confounder\n(GIA mean Γ = {g_gia_mean:.2f})",
    )

    specs = [
        (
            "gas_pct",
            f"Gas ({eb_dr_rows.loc['gas_pct', 'att_pct']:+.1f}%, Γ* = {eb_dr_rows.loc['gas_pct', 'msm_gamma_star']:.2f})",
            PAL["gas"],
        ),
        (
            "co2_2030_pct",
            f"2030 CO₂ ({eb_dr_rows.loc['co2_2030_pct', 'att_pct']:+.1f}%, Γ* = {eb_dr_rows.loc['co2_2030_pct', 'msm_gamma_star']:.2f})",
            PAL["co2"],
        ),
        (
            "elec_pct",
            f"Electricity ({eb_dr_rows.loc['elec_pct', 'att_pct']:+.1f}%, Γ* = {eb_dr_rows.loc['elec_pct', 'msm_gamma_star']:.2f})",
            PAL["elec"],
        ),
    ]
    for oc, lab, col in specs:
        sub = eb_msm[eb_msm["outcome"] == oc].sort_values("gamma")
        g = sub["gamma"].to_numpy()
        ax.fill_between(g, sub["att_lo_pct"], sub["att_hi_pct"], color=col, alpha=0.22, label=lab)
        ax.plot(g, sub["att_lo_pct"], color=col, lw=1.8)
        ax.plot(g, sub["att_hi_pct"], color=col, lw=1.8)
        if oc == "gas_pct":
            # Plot Gas 95% trust-cluster sampling CI at Gamma=1 + trajectory separately
            ax.plot(g, sub["ci95_lo_pct"], color=col, lw=1.0, ls=":")
            ax.plot(
                g, sub["ci95_hi_pct"], color=col, lw=1.0, ls=":", label="Gas 95% trust-cluster CI"
            )

    ax.set_xlim(1.0, 3.00)
    ax.set_ylim(-65, 62)
    ax.set_xlabel("Unobserved confounding strength Γ (odds-ratio bound)")
    ax.set_ylabel("Sharp ATT identification interval (%)")
    ax.set_title("(a) ERIC Heat-Pump MSM (EB-DR, SMD < 0.001)", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper left", fontsize=6.6)

    # ------------------------------------------------------------------ #
    # (b) Breakdown Threshold Gamma* vs. Observed NHS Confounders
    # ------------------------------------------------------------------ #
    ax = axes[1]
    ax.axvline(1.0, color=PAL["dark"], lw=0.9)
    obs_top = obs.head(5)
    labels_b = [
        "HP → Gas\n(EB-DR Γ*)",
        "HP → 2030 CO₂\n(EB-DR Γ*)",
        "HP → Electricity\n(EB-DR Γ*)",
        "Floor area (GIA)\n[obs. confounder]",
        "NHS region/geo\n[obs. confounder]",
        "Gas / elec ratio\n[obs. confounder]",
        "Elec intensity\n[obs. confounder]",
        "Build year\n[obs. confounder]",
    ]
    vals_b = [
        float(eb_dr_rows.loc["gas_pct", "msm_gamma_star"]),
        float(eb_dr_rows.loc["co2_2030_pct", "msm_gamma_star"]),
        float(eb_dr_rows.loc["elec_pct", "msm_gamma_star"]),
        float(obs_top.iloc[0]["mean_gamma_obs"]),
        float(obs_top.iloc[1]["mean_gamma_obs"]),
        float(obs_top.iloc[2]["mean_gamma_obs"]),
        float(obs_top.iloc[3]["mean_gamma_obs"]),
        float(obs_top.iloc[4]["mean_gamma_obs"]),
    ]
    aipw_ref = [
        float(aipw_brk["Heat Pumps -> Gas (%)"]["breakdown_gamma_point"]),
        float(aipw_brk["Heat Pumps -> CO2 2030 grid (%)"]["breakdown_gamma_point"]),
        float(aipw_brk["Heat Pumps -> Electricity (%)"]["breakdown_gamma_point"]),
    ] + [np.nan] * 5
    p90_b = [np.nan, np.nan, np.nan] + [float(obs_top.iloc[i]["p90_gamma_obs"]) for i in range(5)]
    cols_b = [PAL["gas"], PAL["co2"], PAL["elec"]] + [PAL["obs"]] * 5

    y_pos = np.arange(len(labels_b))[::-1]
    ax.barh(y_pos, [v - 1.0 for v in vals_b], left=1.0, height=0.58, color=cols_b, alpha=0.88)
    for idx_i, (yi, v, ar, p90, c) in enumerate(zip(y_pos, vals_b, aipw_ref, p90_b, cols_b)):  # noqa: B905
        if np.isfinite(p90):
            ax.plot([v, p90], [yi, yi], color="#374151", lw=1.4)
            ax.scatter([p90], [yi], color="#374151", s=22, zorder=5)
            ax.text(
                p90 + 0.04,
                yi,
                f"{v:.2f} (p90 {p90:.2f})",
                va="center",
                fontsize=6.9,
                color="#374151",
            )
        else:
            ax.scatter(
                [ar],
                [yi],
                facecolors="white",
                edgecolors=PAL["dark"],
                s=34,
                lw=1.2,
                zorder=6,
                label="Cross-fitted AIPW Γ*" if idx_i == 0 else None,
            )
            ax.text(
                max(v, ar) + 0.06,
                yi,
                f"{v:.2f} (AIPW {ar:.2f})",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color=c,
            )

    ax.axhline(4.5, color="#9CA3AF", lw=0.9, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.4)
    ax.set_xlim(1.0, 3.85)
    ax.set_xlabel("Odds-ratio shift Γ (bar = EB-DR / mean, ○ = AIPW, ● = p90)")
    ax.set_title("(b) Breakdown Γ* vs. Observed NHS Confounders", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower right", fontsize=6.9)

    # ------------------------------------------------------------------ #
    # (c) Heteroscedastic Two-Sided Contrast Jesson Gamma-Bounds + Two-Way Clustered 95% CIs
    # ------------------------------------------------------------------ #
    ax = axes[2]
    ax.axhline(0, color=PAL["dark"], lw=0.9, ls=":")
    ax.axvline(15.0, color="#9CA3AF", lw=0.8, ls=":")

    aud_dir = PROJECT_ROOT / "code" / "reports" / "audit_2026_12"
    jes_het = pd.read_csv(aud_dir / "binning_jesson_twoway_het_curves.csv")
    j_aud = pd.read_csv(aud_dir / "binning_jesson_distributional_audit.csv")
    j_aud_a = j_aud[j_aud["spec"] == "Spec A"].set_index(["group", "contrast"])

    for grp, col, offset, g_title in (
        ("inpatient", PAL["inp"], -0.22, "Inpatient"),
        ("outpatient", PAL["out"], +0.22, "Outpatient"),
    ):
        rc = j_aud_a.loc[(grp, "Cold tail (<-2 C vs 15 C)")]
        rh = j_aud_a.loc[(grp, "Heat tail (>=24 C vs 15 C)")]
        lab_g = (
            f"{g_title} (het Γ* cold={rc['gamma_star_norm_heterosced']:.2f} "
            f"[emp {rc['gamma_star_nonparam_empirical']:.2f}], "
            f"heat={rh['gamma_star_norm_heterosced']:.2f} [emp {rh['gamma_star_nonparam_empirical']:.2f}])"
        )
        g1 = jes_het[(jes_het["group"] == grp) & (jes_het["gamma"] == 1.0)].sort_values("bin_mid_c")
        g15 = jes_het[(jes_het["group"] == grp) & (jes_het["gamma"] == 1.5)].sort_values(
            "bin_mid_c"
        )
        g20 = jes_het[(jes_het["group"] == grp) & (jes_het["gamma"] == 2.0)].sort_values(
            "bin_mid_c"
        )
        x_t = g1["bin_mid_c"].to_numpy()
        ax.fill_between(
            x_t, g20["het_twosided_lo_pct"], g20["het_twosided_hi_pct"], color=col, alpha=0.09
        )
        ax.fill_between(
            x_t, g15["het_twosided_lo_pct"], g15["het_twosided_hi_pct"], color=col, alpha=0.18
        )
        ax.plot(x_t, g1["point_pct"], color=col, lw=2.0, label=lab_g)
        y_pt = g1["point_pct"].to_numpy()
        err_lo = np.maximum(y_pt - g1["twoway_ci95_lo_pct"].to_numpy(), 0.0)
        err_hi = np.maximum(g1["twoway_ci95_hi_pct"].to_numpy() - y_pt, 0.0)
        ax.errorbar(
            x_t + offset,
            y_pt,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor=col,
            elinewidth=1.05,
            capsize=2.0,
            alpha=0.88,
            zorder=5,
        )

    ax.errorbar(
        [],
        [],
        yerr=[1],
        fmt="none",
        ecolor="#374151",
        elinewidth=1.2,
        capsize=2.2,
        label="Two-way (site+week) 95% CI",
    )
    ax.fill_between(
        [], [], [], color="#6B7280", alpha=0.22, label="Heteroscedastic 2-sided Γ = 1.5"
    )
    ax.fill_between(
        [], [], [], color="#6B7280", alpha=0.10, label="Heteroscedastic 2-sided Γ = 2.0"
    )

    ax.set_xlim(-3.8, 25.8)
    ax.set_ylim(-20, 66)
    ax.set_xlabel("Daily mean temperature (°C)")
    ax.set_ylabel("Controlled demand contrast vs. 15 °C (%)")
    ax.set_title("(c) Heteroscedastic 2-Sided Jesson Γ-Bounds", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper center", fontsize=5.8)

    fig.suptitle(
        "Causal Sensitivity to Unobserved Confounding (Exact Entropy-Balanced MSM & Two-Sided Jesson Contrast Bounds)",
        fontsize=11.3,
        fontweight="bold",
        y=1.02,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    name = "fig_p2_causal_sensitivity"
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=600)
    plt.close(fig)
    eb_msm.to_csv(FIG_DIR / f"{name}_data.csv", index=False)
    print(f"Saved {name} (.pdf, 600 DPI .png, _data.csv)")


if __name__ == "__main__":
    main()
