"""Generate publication-grade figures (PDF + 600 DPI PNG + _data.csv sidecars) for Papers 1 & 2.

Figures (saved to code/reports/figures/temperature_policy/):
  Paper 1 (Forecasting — Temperature & Extreme-Weather Response):
    fig1_counterfactual_temp_curves  : 2x2 hero (pooled curves vs TWFE, warm vs cool 6w context flip,
                                       24h diurnal heat profile vs TWFE, 80% interval width expansion)
    fig2_site_heterogeneity_probing  : 1x3 hero (zero-shot T0-gamma scatter vs EB causal slopes,
                                       real 2025/26 heatwave uplift Timestral vs observed, model r/AUC/capture)
    fig3_extreme_weather_forecasting : 1x3 hero (multi-model extreme nMAE vs 80% coverage frontier,
                                       heatwave solar/temp ablation, predicted vs observed event uplift)
  Paper 2 (Causal ML -> Facility Policy & Retrofits):
    fig4_causal_ml_four_mechanisms   : 1x2 hero (4-outcome calibrated CATE recovery & post-2025 validation
                                       vs placebo, nested shrinkage calibration slopes)
    fig5_policy_targeting_qini       : 1x3 hero (Summer 16-20 peak Qini, Warm-night BMS Qini,
                                       unseen 2025/26 extreme-event surge prediction benchmark)
    fig6_national_retrofit_policy    : 1x3 hero (2,642-site ERIC Doubly-Robust AIPW retrofits,
                                       631-site England hybrid vs 100% HP climate tiers, 161-site CHP cliff)

Data governance Rule 4: ZERO hospital names or ODS site codes in any figure or sidecar CSV.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sense_energy.config import PROJECT_ROOT

P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
P2_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
FIG_DIR = PROJECT_ROOT / "code" / "reports" / "figures" / "temperature_policy"

# Colorblind-safe Okabe-Ito / publication palette
PAL = {
    "twfe": "#111827",
    "t0gamma": "#0072B2",
    "timestral": "#009E73",
    "chronos2": "#E69F00",
    "lightgbm_ifs": "#CC79A7",
    "lightgbm_ifs_heat": "#D55E00",
    "timesfm3": "#56B4E9",
    "tabpfn": "#8B5CF6",
    "tirex2": "#6B7280",
    "riser": "#D55E00",
    "faller": "#0072B2",
    "neutral": "#9CA3AF",
    "chp": "#7C3AED",
    "ok": "#009E73",
    "bat": "#E69F00",
    "thm": "#56B4E9",
    "grid": "#D55E00",
}

MODEL_LABEL = {
    "t0gamma": "T0-gamma (zero-shot)",
    "timestral": "Timestral-209M (zero-shot)",
    "chronos2": "Chronos-2 (zero-shot)",
    "lightgbm_ifs": "LightGBM + IFS (2y trained)",
    "lightgbm_ifs_heat": "LightGBM + IFS Heat",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _save(fig: plt.Figure, name: str, sidecar: pd.DataFrame | None = None) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=600)
    plt.close(fig)
    if sidecar is not None:
        # Enforce Rule 4: strip any site_code / site_name / trust_name columns if present
        drop_cols = [
            c
            for c in sidecar.columns
            if any(k in c.lower() for k in ("site_code", "site_name", "trust_name"))
        ]
        sidecar.drop(columns=drop_cols, errors="ignore").to_csv(
            FIG_DIR / f"{name}_data.csv", index=False
        )
    print(f"Saved {name} (.pdf, 600 DPI .png, _data.csv)", flush=True)


# --------------------------------------------------------------------------- #
# Figure 1: Counterfactual Temperature-Response Curves & In-Context Regime Flip
# --------------------------------------------------------------------------- #


def plot_fig1() -> None:
    curves = pd.read_csv(P1_DIR / "counterfactual_curves.csv")
    ctx = pd.read_csv(P1_DIR / "counterfactual_by_context_season.csv")
    hr = pd.read_csv(P1_DIR / "counterfactual_hourly.csv")
    twfe_c = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "weather_response" / "curve.csv")
    twfe_h = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "weather_response" / "hourly.csv")

    # Controlled TWFE average across inpatient + outpatient (non-CHP) for daily mean
    tc = twfe_c[
        (twfe_c["group"].isin(["inpatient", "outpatient"]))
        & (twfe_c["outcome"] == "daily mean")
        & (twfe_c["variable"] == "daily mean")
    ]
    tc_avg = tc.groupby("bin_mid")[["coef_pct", "lo_pct", "hi_pct"]].mean().reset_index()

    # Controlled TWFE hourly profile at hottest bin (25 C daily mean, ~ +10 C above 15 C)
    th = twfe_h[(twfe_h["group"].isin(["inpatient", "outpatient"])) & (twfe_h["bin_mid"] == 25.0)]
    th_avg = th.groupby("hour")[["coef_pct", "lo_pct", "hi_pct"]].mean().reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    plt.subplots_adjust(wspace=0.31, hspace=0.36)

    models_plot = ["t0gamma", "timestral", "chronos2", "lightgbm_ifs"]
    styles = {
        "t0gamma": dict(color=PAL["t0gamma"], lw=2.1, marker="o", ms=4.5, ls="-"),
        "timestral": dict(color=PAL["timestral"], lw=2.0, marker="s", ms=4.2, ls="-"),
        "chronos2": dict(color=PAL["chronos2"], lw=2.0, marker="^", ms=4.5, ls="-"),
        "lightgbm_ifs": dict(color=PAL["lightgbm_ifs"], lw=2.1, marker="D", ms=4.0, ls="--"),
    }

    # (a) Pooled counterfactual curves vs Controlled TWFE ground truth
    ax = axes[0, 0]
    ax.axhline(0, color="#6B7280", lw=0.8, ls=":")
    ax.axvline(15.0, color="#6B7280", lw=0.8, ls=":")
    ax.fill_between(
        tc_avg["bin_mid"], tc_avg["lo_pct"], tc_avg["hi_pct"], color=PAL["twfe"], alpha=0.14
    )
    ax.plot(
        tc_avg["bin_mid"],
        tc_avg["coef_pct"],
        color=PAL["twfe"],
        lw=2.6,
        label="Controlled TWFE ground truth",
    )
    c_noc = curves[curves["group"] == "no_chp"]
    for m in models_plot:
        gm = c_noc[c_noc["model"] == m].sort_values("delta_t")
        ax.fill_between(
            gm["t_implied_mean"],
            gm["pct_mean_lo"],
            gm["pct_mean_hi"],
            color=styles[m]["color"],
            alpha=0.10,
        )
        ax.plot(gm["t_implied_mean"], gm["pct_mean"], label=MODEL_LABEL[m], **styles[m])
    ax.set_title("(a) Implied Temperature Curve vs. Controlled TWFE", loc="left")
    ax.set_xlabel("Implied daily mean temperature (°C)")
    ax.set_ylabel("Demand change vs. 15 °C neutral (%)")
    ax.set_xlim(-4.5, 32.0)
    ax.set_ylim(-4.5, 32.0)
    ax.annotate(
        "LightGBM saturates\nabove +12 °C (+6.6→+7.0%)",
        xy=(29.8, 7.2),
        xytext=(17.2, 16.8),
        fontsize=7.7,
        color=PAL["lightgbm_ifs"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["lightgbm_ifs"], lw=1.0),
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", fontsize=7.5)

    # (b) In-Context Regime Conditioning: Warm 6w Context vs Cool 6w Context
    ax = axes[0, 1]
    ax.axhline(0, color="#6B7280", lw=0.8, ls=":")
    ax.axvline(0, color="#6B7280", lw=0.8, ls=":")
    for m in ("t0gamma", "chronos2", "lightgbm_ifs"):
        gw = ctx[(ctx["model"] == m) & (ctx["season_ctx"] == "warm_context")].sort_values("delta_t")
        gc = ctx[(ctx["model"] == m) & (ctx["season_ctx"] == "cool_context")].sort_values("delta_t")
        short = {"t0gamma": "T0-gamma", "chronos2": "Chronos-2", "lightgbm_ifs": "LightGBM"}[m]
        ax.plot(
            gw["delta_t"],
            gw["pct_mean"],
            color=PAL[m],
            lw=2.2,
            ls="-",
            marker="o",
            ms=4.0,
            label=f"{short}: warm 6w ctx",
        )
        ax.plot(
            gc["delta_t"],
            gc["pct_mean"],
            color=PAL[m],
            lw=1.8,
            ls="--",
            marker="x",
            ms=4.5,
            alpha=0.88,
            label=f"{short}: cool 6w ctx",
        )
    ax.set_title("(b) In-Context Regime Flip (Warm vs. Cool 6w Context)", loc="left")
    ax.set_xlabel("Counterfactual temperature shift ΔT (°C from neutral)")
    ax.set_ylabel("Demand change vs. ΔT = 0 °C (%)")
    ax.set_xlim(-19.0, 17.5)
    ax.set_ylim(-9.8, 12.2)
    ax.annotate(
        "Cool 6w ctx: TSFMs\nflip sign in heat!",
        xy=(15.2, -5.8),
        xytext=(1.0, -4.6),
        fontsize=7.6,
        color="#B45309",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.82),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0),
    )
    ax.annotate(
        "Warm 6w ctx:\nT0-gamma +9.4% heat,\n0% cold",
        xy=(15.5, 9.4),
        xytext=(-10.0, 8.6),
        fontsize=7.5,
        color=PAL["t0gamma"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["t0gamma"], lw=1.0),
    )
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.94, ncol=2, loc="lower left", fontsize=7.0
    )

    # (c) 24-Hour Diurnal Heat Profile (dT = +12 C on warm context vs TWFE hourly at 25 C)
    ax = axes[1, 0]
    ax.axhline(0, color="#6B7280", lw=0.8, ls=":")
    ax.axvspan(16, 20, color="#FEF3C7", alpha=0.65, label="16:00–20:00 peak window")
    ax.fill_between(
        th_avg["hour"], th_avg["lo_pct"], th_avg["hi_pct"], color=PAL["twfe"], alpha=0.12
    )
    ax.plot(
        th_avg["hour"],
        th_avg["coef_pct"],
        color=PAL["twfe"],
        lw=2.5,
        label="TWFE ground truth (25 °C day)",
    )
    h_sub = hr[(hr["group"] == "no_chp_warm_ctx") & (hr["delta_t"] == 12.0)]
    for m in models_plot:
        gm = h_sub[h_sub["model"] == m].sort_values("hour")
        ax.plot(gm["hour"], gm["pct_change"], label=MODEL_LABEL[m], **styles[m])
    ax.set_title("(c) 24-Hour Diurnal Heat Profile (ΔT = +12 °C)", loc="left")
    ax.set_xlabel("Local hour of day")
    ax.set_ylabel("Hourly demand change (%)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 23)
    ax.set_ylim(-4.0, 22.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", fontsize=7.3)

    # (d) Probabilistic 80% Interval Width Expansion across Extremes
    ax = axes[1, 1]
    ax.axhline(0, color="#6B7280", lw=0.8, ls=":")
    ax.axvline(0, color="#6B7280", lw=0.8, ls=":")
    for m in models_plot:
        gm = c_noc[c_noc["model"] == m].sort_values("delta_t")
        ax.fill_between(
            gm["delta_t"],
            gm["pct_width80_lo"],
            gm["pct_width80_hi"],
            color=styles[m]["color"],
            alpha=0.10,
        )
        ax.plot(gm["delta_t"], gm["pct_width80"], label=MODEL_LABEL[m], **styles[m])
    ax.set_title("(d) Probabilistic Uncertainty Expansion ([q10, q90])", loc="left")
    ax.set_xlabel("Counterfactual temperature shift ΔT (°C from neutral)")
    ax.set_ylabel("80% interval width expansion vs. ΔT = 0 °C (%)")
    ax.set_xlim(-19.0, 17.5)
    ax.set_ylim(-6.0, 92.0)
    ax.annotate(
        "Tree-leaf ceiling:\n+15.9% → +16.1%",
        xy=(15.5, 16.1),
        xytext=(4.2, -3.5),
        fontsize=7.5,
        color=PAL["lightgbm_ifs"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["lightgbm_ifs"], lw=1.0),
    )
    ax.annotate(
        "T0-gamma widens +69%\n(keeps 80% coverage)",
        xy=(15.5, 68.8),
        xytext=(2.5, 76.5),
        fontsize=7.5,
        color=PAL["t0gamma"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["t0gamma"], lw=1.0),
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper left", fontsize=7.4)

    fig.suptitle(
        "Counterfactual Temperature-Response Probing of Probabilistic Forecasters (Non-CHP Healthcare Sites, n = 79)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    _save(fig, "fig1_counterfactual_temp_curves", sidecar=ctx)


# --------------------------------------------------------------------------- #
# Figure 2: Site-Level Heterogeneity Probing & Real Heatwave Uplift Ranking
# --------------------------------------------------------------------------- #


def plot_fig2() -> None:
    sl = pd.read_csv(P1_DIR / "counterfactual_site_slopes.csv")
    het = pd.read_csv(P1_DIR / "counterfactual_heterogeneity_alignment.csv")
    attr_sd = pd.read_csv(P1_DIR / "real_event_site_day_attribution.csv")
    attr_sum = pd.read_csv(P1_DIR / "real_event_attribution.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    plt.subplots_adjust(wspace=0.32)

    # (a) Scatter: Zero-Shot T0-gamma warm-context heat slope vs Empirical-Bayes causal slope
    ax = axes[0]
    g_t0 = sl[(sl["model"] == "t0gamma") & (sl["site_group"] != "on-site CHP")].dropna(
        subset=["cf_heat_slope_warmctx_pct", "eb_heat_pct"]
    )
    ax.axhline(0, color="#9CA3AF", lw=0.8, ls=":")
    ax.axvline(0, color="#9CA3AF", lw=0.8, ls=":")
    for rc, col, lab in (
        ("cooling riser", PAL["riser"], "Cooling riser (n=32)"),
        ("neutral / other", PAL["neutral"], "Neutral (n=29)"),
        ("heating-tail faller", PAL["faller"], "Heating-tail faller (n=18)"),
    ):
        sub = g_t0[g_t0["response_class"] == rc]
        ax.scatter(
            sub["eb_heat_pct"],
            sub["cf_heat_slope_warmctx_pct"],
            c=col,
            s=36,
            alpha=0.82,
            edgecolors="white",
            lw=0.5,
            label=lab,
        )
    # OLS trend line
    b1, b0 = np.polyfit(g_t0["eb_heat_pct"], g_t0["cf_heat_slope_warmctx_pct"], 1)
    xs = np.linspace(g_t0["eb_heat_pct"].min(), g_t0["eb_heat_pct"].max(), 50)
    ax.plot(xs, b0 + b1 * xs, color=PAL["twfe"], lw=1.6, ls="--")
    ax.set_title("(a) Zero-Shot T0-gamma vs. Causal Slope", loc="left")
    ax.set_xlabel("Controlled EB causal heat slope (%/°C)")
    ax.set_ylabel("Zero-shot T0-gamma warm-ctx probe (%/°C)")
    ax.text(
        0.04,
        0.95,
        "r = 0.768, ρ = 0.770\nRiser vs. Faller AUC = 0.950\n(zero metadata, 6w context)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
    )
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=7.4)

    # (b) Real 2025/26 Heatwave Site Uplift: Timestral (IFS) vs Observed
    ax = axes[1]
    hw_ts = attr_sd[
        (attr_sd["model"] == "timestral")
        & (attr_sd["variant"] == "ifs")
        & (attr_sd["event_type"] == "heatwave")
    ].dropna(subset=["obs_uplift_pct", "pred_uplift_pct"])
    by_s = (
        hw_ts.groupby(["site_code", "site_group"])[["obs_uplift_pct", "pred_uplift_pct"]]
        .mean()
        .reset_index()
    )
    ax.axhline(0, color="#9CA3AF", lw=0.8, ls=":")
    ax.axvline(0, color="#9CA3AF", lw=0.8, ls=":")
    lim_lo = min(-15, by_s["obs_uplift_pct"].min() - 3)
    lim_hi = max(45, by_s["obs_uplift_pct"].max() + 5)
    ax.plot(
        [lim_lo, lim_hi],
        [lim_lo, lim_hi],
        color="#9CA3AF",
        lw=1.2,
        ls=":",
        label="1:1 reference line",
    )
    for sg, col, lab in (
        ("inpatient", PAL["t0gamma"], "Inpatient"),
        ("outpatient", PAL["timestral"], "Outpatient"),
        ("on-site CHP", PAL["chp"], "On-site CHP"),
    ):
        sub = by_s[by_s["site_group"] == sg]
        ax.scatter(
            sub["obs_uplift_pct"],
            sub["pred_uplift_pct"],
            c=col,
            s=38,
            alpha=0.82,
            edgecolors="white",
            lw=0.5,
            label=lab,
        )
    b1h, b0h = np.polyfit(by_s["obs_uplift_pct"], by_s["pred_uplift_pct"], 1)
    xh = np.linspace(by_s["obs_uplift_pct"].min(), by_s["obs_uplift_pct"].max(), 50)
    ax.plot(xh, b0h + b1h * xh, color=PAL["twfe"], lw=1.6, ls="--")
    ax.set_title("(b) Real 2025 Heatwaves: Timestral", loc="left")
    ax.set_xlabel("Metered surge vs. matched weekdays (%)")
    ax.set_ylabel("Forecast Δ: F(IFS) − F(15 °C) (%)")
    ax.text(
        0.04,
        0.95,
        "r = 0.893 (n = 66 sites)\nSeparate baselines:\nF(IFS)−F(15 °C) vs. matched wkdays",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
    )
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=7.4)

    # (c) Grouped bar: Site-Level Alignment Across Models (Pearson r & Riser-vs-Faller AUC)
    ax = axes[2]
    m_order = ["chronos2", "timestral", "t0gamma", "lightgbm_ifs"]
    m_short = [
        "Chronos-2\n(0-shot)",
        "Timestral\n(0-shot)",
        "T0-gamma\n(0-shot)",
        "LightGBM\n(2y trained)",
    ]
    x = np.arange(len(m_order))
    w = 0.21

    def _get_het(target_name: str, col: str) -> list[float]:
        s = het[het["target"] == target_name].set_index("model")[col]
        return [float(s.loc[m]) for m in m_order]

    hw_r = attr_sum[
        (attr_sum["variant"] == "ifs") & (attr_sum["event_type"] == "heatwave")
    ].set_index("model")["site_corr_r"]
    r_cold = _get_het("cold_slope_coolctx", "pearson_r")
    r_heat = _get_het("heat_slope_eb_warmctx", "pearson_r")
    r_real_hw = [float(hw_r.loc[m]) for m in m_order]
    auc_rf = _get_het("heat_slope_eb_warmctx", "riser_vs_faller_auc")

    ax.bar(x - 1.5 * w, r_cold, width=w, color=PAL["timesfm3"], label="Cold probe r (cool ctx)")
    ax.bar(x - 0.5 * w, r_heat, width=w, color=PAL["t0gamma"], label="Heat probe r (warm ctx)")
    ax.bar(x + 0.5 * w, r_real_hw, width=w, color=PAL["riser"], label="Real 2025 heatwave r")
    ax.bar(x + 1.5 * w, auc_rf, width=w, color=PAL["timestral"], label="Riser vs. Faller AUC")
    for xi, val in zip(x + 1.5 * w, auc_rf):  # noqa: B905
        ax.text(
            xi,
            val + 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=PAL["timestral"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(m_short)
    ax.set_ylim(0.0, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Site-level correlation (r) / ROC AUC")
    ax.set_title("(c) Site Heterogeneity Alignment", loc="left")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.94, loc="upper center", ncol=2, fontsize=6.9
    )

    fig.suptitle(
        "Zero-Shot Foundation Models Recover Site-Specific Temperature Heterogeneity Without Metadata",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "fig2_site_heterogeneity_probing", sidecar=het)


# --------------------------------------------------------------------------- #
# Figure 3: Extreme-Weather Forecasting Audit, Solar Ablation & Uplift Capture
# --------------------------------------------------------------------------- #


def plot_fig3() -> None:
    ea = pd.read_csv(P1_DIR / "extreme_audit.csv")
    ab = pd.read_csv(P1_DIR / "ssrd_extreme_ablation.csv")
    attr = pd.read_csv(P1_DIR / "real_event_attribution.csv")  # noqa: F841

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))
    plt.subplots_adjust(wspace=0.30)

    # (a) Accuracy vs 80% Coverage Frontier on Multi-Day Winter Cold (2-6 C, 15d) and Heat (Tmax >= 28 C)
    ax = axes[0]
    ax.axvline(80.0, color="#111827", lw=1.1, ls="--", alpha=0.7)
    ax.axvspan(77.5, 82.5, color="#D1FAE5", alpha=0.45, label="80% ± 2.5pp target band")
    show_m = [
        ("chronos2", "Chronos-2 (no wx)", "o", "#9CA3AF"),
        ("chronos2_ifs", "Chronos-2 + IFS", "o", PAL["chronos2"]),
        ("t0gamma_ifs", "T0-gamma + IFS", "s", PAL["t0gamma"]),
        ("timestral_ifs", "Timestral + IFS", "D", PAL["timestral"]),
        ("timesfm3_ifs", "TimesFM-3 + IFS", "^", PAL["timesfm3"]),
        ("tirex2_ifs", "TiRex-2 + IFS", "v", PAL["tirex2"]),
        ("lightgbm_ifs", "LightGBM + IFS", "P", PAL["lightgbm_ifs"]),
        ("lightgbm_ifs_heat", "LightGBM + Heat", "X", PAL["lightgbm_ifs_heat"]),
    ]
    sub_h = ea[(ea["regime"] == "tmax_ge_28")].set_index("model")
    sub_c = ea[(ea["regime"] == "tmean_2_6")].set_index("model")
    for m, lab, mk, col in show_m:
        if m not in sub_h.index:
            continue
        ax.scatter(
            sub_h.loc[m, "cov80_pct"],
            sub_h.loc[m, "nmae_pct"],
            marker=mk,
            s=68,
            color=col,
            edgecolors="white",
            lw=0.6,
            label=lab,
            zorder=4,
        )
        ax.scatter(
            sub_c.loc[m, "cov80_pct"],
            sub_c.loc[m, "nmae_pct"],
            marker=mk,
            s=50,
            facecolors="none",
            edgecolors=col,
            lw=1.4,
            zorder=3,
        )
        ax.plot(
            [sub_h.loc[m, "cov80_pct"], sub_c.loc[m, "cov80_pct"]],
            [sub_h.loc[m, "nmae_pct"], sub_c.loc[m, "nmae_pct"]],
            color=col,
            lw=0.9,
            alpha=0.5,
        )
    ax.text(
        67.2,
        6.95,
        "Filled: Tmax ≥ 28 °C (4d)  |  Hollow: 2–6 °C (15d)",
        fontsize=7.0,
        color="#374151",
        style="italic",
    )
    ax.set_title("(a) Multi-Day Cold vs. Heat nMAE & Coverage", loc="left")
    ax.set_xlabel("Empirical 80% interval coverage (%)")
    ax.set_ylabel("Pooled nMAE (%) — lower is better (all 91)")
    ax.set_xlim(66.5, 85.0)
    ax.set_ylim(6.6, 15.8)
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.94, loc="upper right", fontsize=6.7, ncol=1
    )

    # (b) Real 2025 Heatwave 16:00-20:00 Peak Signed Bias across neutral_15c -> IFS -> ERA5 -> ERA5+ssrd
    ax = axes[1]
    hw_ab = ab[(ab["event_type"] == "heatwave") & (ab["group"] == "all_sites")]
    m_list = ["chronos2", "t0gamma", "timestral", "lightgbm_ifs"]
    m_lab = ["Chronos-2", "T0-gamma", "Timestral", "LightGBM"]
    variants = [
        ("neutral_15c", "Counterfactual 15 °C", "#9CA3AF"),
        ("ifs", "IFS forecast", PAL["t0gamma"]),
        ("era5", "Realised ERA5", PAL["timestral"]),
        ("era5_ssrd", "ERA5 + Solar (ssrd)", PAL["riser"]),
    ]
    x = np.arange(len(m_list))
    w = 0.19
    ax.axhline(0, color="#111827", lw=0.9)
    for vi, (vkey, vlab, col) in enumerate(variants):
        vals = []
        for m in m_list:
            row = hw_ab[(hw_ab["model"] == m) & (hw_ab["variant"] == vkey)]
            vals.append(float(row["peak16_20_bias_pct"].iloc[0]) if len(row) else np.nan)
        offs = (vi - 1.5) * w
        ax.bar(x + offs, vals, width=w, color=col, label=vlab)
        for bi, val in enumerate(vals):
            if np.isfinite(val):
                ax.text(
                    x[bi] + offs,
                    val - 0.5,
                    f"{val:.1f}",
                    ha="center",
                    va="top",
                    fontsize=6.4,
                    rotation=90 if abs(val) > 10 else 0,
                    color="#111827",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(m_lab)
    ax.set_ylim(-27.2, 2.2)
    ax.set_ylabel("16:00–20:00 peak signed bias (%)")
    ax.set_title("(b) Real Heatwave Peak Bias & Solar Ablation", loc="left")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.94, loc="lower center", ncol=2, fontsize=6.8
    )

    # (c) Identical-Baseline Comparison (vs. 15 C on Non-CHP Sites): Forecast F(IFS)-F(15C) vs Controlled TWFE(T_event)-TWFE(15C)
    ax = axes[2]
    id_ev = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "audit_2026_12" / "paper1_identical_baseline_events.csv"
    )
    id_noc = id_ev[id_ev["site_set"] == "no_chp"]
    y_pos = np.arange(len(m_list))
    h_bar = 0.34
    twfe_cs = float(
        id_noc[id_noc["event_type"] == "cold spell"]["twfe_controlled_vs_15c_pct"].iloc[0]
    )
    twfe_hw = float(
        id_noc[id_noc["event_type"] == "heatwave"]["twfe_controlled_vs_15c_pct"].iloc[0]
    )
    obs_cs = float(  # noqa: F841
        id_noc[id_noc["event_type"] == "cold spell"]["metered_vs_matched_wkday_pct"].iloc[0]
    )
    obs_hw = float(  # noqa: F841
        id_noc[id_noc["event_type"] == "heatwave"]["metered_vs_matched_wkday_pct"].iloc[0]
    )
    ax.axvline(
        twfe_cs,
        color=PAL["t0gamma"],
        lw=1.7,
        ls="--",
        label=f"TWFE cold vs. 15 °C (+{twfe_cs:.1f}%)",
    )
    ax.axvline(
        twfe_hw, color=PAL["riser"], lw=1.7, ls="--", label=f"TWFE heat vs. 15 °C (+{twfe_hw:.1f}%)"
    )

    cs_vals = [
        float(
            id_noc[(id_noc["model"] == m) & (id_noc["event_type"] == "cold spell")][
                "forecast_vs_15c_pct"
            ].iloc[0]
        )
        for m in m_list
    ]
    hw_vals = [
        float(
            id_noc[(id_noc["model"] == m) & (id_noc["event_type"] == "heatwave")][
                "forecast_vs_15c_pct"
            ].iloc[0]
        )
        for m in m_list
    ]

    ax.barh(
        y_pos + h_bar / 2,
        cs_vals,
        height=h_bar,
        color=PAL["timesfm3"],
        label="Forecast cold: F(IFS) − F(15 °C)",
    )
    ax.barh(
        y_pos - h_bar / 2,
        hw_vals,
        height=h_bar,
        color=PAL["chronos2"],
        label="Forecast heat: F(IFS) − F(15 °C)",
    )
    for yi, vc, vh in zip(y_pos, cs_vals, hw_vals):  # noqa: B905
        ax.text(
            vc + 0.3,
            yi + h_bar / 2,
            f"+{vc:.1f}% ({100 * vc / twfe_cs:.0f}%)",
            va="center",
            fontsize=6.6,
            color=PAL["t0gamma"],
            fontweight="bold",
        )
        ax.text(
            vh + 0.3,
            yi - h_bar / 2,
            f"+{vh:.1f}% ({100 * vh / twfe_hw:.0f}%)",
            va="center",
            fontsize=6.6,
            color=PAL["riser"],
            fontweight="bold",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_lab)
    ax.set_xlim(0, 24.5)
    ax.set_ylim(-0.6, 5.25)
    ax.set_xlabel("Non-CHP demand shift vs. identical 15 °C baseline (%)")
    ax.set_title("(c) Identical-Baseline Event Shift (Non-CHP)", loc="left")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.95, loc="upper center", ncol=1, fontsize=6.4
    )

    fig.suptitle(
        "Extreme-Temperature Forecasting Performance, Solar Ablation, and Identical-Baseline Event Shifts",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "fig3_extreme_weather_forecasting", sidecar=id_ev)


# --------------------------------------------------------------------------- #
# Figure 4: Multi-Outcome Fold-Honest Causal ML vs Zero-Shot TSFM Probing
# --------------------------------------------------------------------------- #


def plot_fig4() -> None:
    s2a = pd.read_csv(P2_DIR / "multi_outcome_summary_clean.csv")
    imp = pd.read_csv(P2_DIR / "feature_importance_4outcomes.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    plt.subplots_adjust(wspace=0.46)

    out_order = ["daily_heat", "peak_afternoon_heat", "warm_night_waste", "cold_electrification"]
    out_lab = [
        "Daily Heat\n(CDD20)",
        "16–20h Peak\n(Tmax > 24 °C)",
        "Warm-Night Waste\n(Tmin > 12 °C)",
        "Cold Exposure\n(HDD14)",
    ]

    # (a) True Variance Recovered (%): Static Causal ML vs +Pre-2025 Sig vs Zero-Shot T0-gamma Probe vs Placebo
    ax = axes[0]
    x = np.arange(len(out_order))
    w = 0.20
    obs = s2a[s2a["feature_set"] == "observables"].set_index("outcome")
    sig = s2a[s2a["feature_set"] == "observables + pre2025_sig"].set_index("outcome")

    v_cf_obs = [100.0 * float(obs.loc[o, "cf_true_var_recovered"]) for o in out_order]
    v_rl_sig = [100.0 * float(sig.loc[o, "rlearner_true_var_recovered"]) for o in out_order]
    v_tsfm = [100.0 * float(sig.loc[o, "tsfm_t0gamma_var_recovered"]) for o in out_order]
    v_plc = [100.0 * float(sig.loc[o, "placebo_mean_r2"]) for o in out_order]

    ax.bar(
        x - 1.5 * w, v_cf_obs, width=w, color=PAL["timesfm3"], label="Causal Forest: ERIC+DEC obs"
    )
    ax.bar(
        x - 0.5 * w,
        v_rl_sig,
        width=w,
        color=PAL["timestral"],
        label="R-learner: obs + pre-2025 sig",
    )
    ax.bar(
        x + 0.5 * w, v_tsfm, width=w, color=PAL["t0gamma"], label="Zero-shot T0-gamma probe (6w)"
    )
    ax.bar(x + 1.5 * w, v_plc, width=w, color="#9CA3AF", label="Site-permutation placebo")

    for xi, v0, v1, v2 in zip(x, v_cf_obs, v_rl_sig, v_tsfm):  # noqa: B905
        if v0 >= 10.0:
            ax.text(
                xi - 1.5 * w,
                v0 + 1.2,
                f"{v0:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#0284C7",
                fontweight="bold",
            )
        if v1 >= 4.0:
            ax.text(
                xi - 0.5 * w,
                v1 + 1.2,
                f"{v1:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=PAL["timestral"],
                fontweight="bold",
            )
        ax.text(
            xi + 0.5 * w,
            v2 + 1.2,
            f"{v2:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=PAL["t0gamma"],
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(out_lab)
    ax.set_ylabel("Share of true between-site variance recovered (%)")
    ax.set_ylim(0, 74)
    ax.set_title("(a) Fold-Honest Variance Recovery Across 4 Mechanisms", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper right", fontsize=7.4)

    # (b) Top Causal Forest Covariate Importances (Physical Asymmetry: Cold vs Warm-Night vs Heat)
    ax = axes[1]
    pretty = {
        "gas_to_elec": "Gas / elec ratio (ERIC)",
        "winter_summer_ratio": "Winter / summer ratio",
        "heat_afternoon_excess": "Afternoon heat sig (pre-25)",
        "sun_day": "Daytime sun slope (pre-25)",
        "night_day_ratio": "Night / day load ratio",
        "summer_tmax": "Local summer Tmax",
        "log_elec_per_m2": "Elec intensity (kWh/m²)",
    }
    cov_keys = list(pretty.keys())
    y_pos = np.arange(len(cov_keys))[::-1]
    h = 0.25

    def _imp_vec(out_name: str, fs: str) -> list[float]:
        g = imp[(imp["outcome"] == out_name) & (imp["feature_set"] == fs)].set_index("covariate")[
            "importance"
        ]
        return [100.0 * float(g.get(k, 0.0)) for k in cov_keys]

    iv_cold = _imp_vec("cold_electrification", "observables")
    iv_wn = _imp_vec("warm_night_waste", "observables + pre2025_sig")
    iv_heat = _imp_vec("daily_heat", "observables + pre2025_sig")

    ax.barh(y_pos + h, iv_cold, height=h, color=PAL["t0gamma"], label="Cold exposure (HDD14)")
    ax.barh(y_pos, iv_wn, height=h, color=PAL["chronos2"], label="Warm-night BMS waste")
    ax.barh(y_pos - h, iv_heat, height=h, color=PAL["riser"], label="Daily heat (CDD20)")

    for yi, vc, vw in zip(y_pos, iv_cold, iv_wn):  # noqa: B905
        if vc >= 10:
            ax.text(
                vc + 0.8,
                yi + h,
                f"{vc:.1f}%",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=PAL["t0gamma"],
            )
        if vw >= 10:
            ax.text(
                vw + 0.8,
                yi,
                f"{vw:.1f}%",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="#B45309",
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([pretty[k] for k in cov_keys], fontsize=8.0)
    ax.set_xlim(0, 59)
    ax.set_xlabel("Causal Forest split importance (%)")
    ax.set_title("(b) Key Drivers Across Temperature Mechanisms", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, loc="lower right", fontsize=7.4)

    fig.suptitle(
        "Fold-Honest Causal ML vs. Zero-Shot Foundation Model Probing Across Four Mechanisms (n = 83 Non-CHP Sites)",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "fig4_causal_ml_four_mechanisms", sidecar=s2a)


# --------------------------------------------------------------------------- #
# Figure 5: Out-of-Fold Policy Targeting (Qini) & Unseen Extreme-Event Prediction
# --------------------------------------------------------------------------- #


def plot_fig5() -> None:
    aud_dir = PROJECT_ROOT / "code" / "reports" / "audit_2026_12"
    qc = pd.read_csv(aud_dir / "paper2_prospective_qini_curves.csv")
    qs = pd.read_csv(aud_dir / "paper2_prospective_qini_audit.csv")
    pr = pd.read_csv(P1_DIR / "operational_audit" / "prospective_3probe_screening.csv")

    fig = plt.figure(figsize=(16.8, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.2], wspace=0.46)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

    rule_styles = [
        ("Oracle (actual 2025/26 surge)", "Oracle (actual 2025/26 surge)", PAL["twfe"], "--", 1.8),
        (
            "Earlier metered events (<2025)",
            "Earlier metered event history (<2025-06-01)",
            PAL["riser"],
            "-",
            2.3,
        ),
        (
            "Debiased 2-hinge linear (<2025)",
            "Debiased 2-hinge linear (<2025-06-01)",
            PAL["timestral"],
            "-",
            2.2,
        ),
        (
            "Timestral (3 pre-season probes)",
            "timestral (3 pre-season probes)",
            PAL["t0gamma"],
            "-",
            1.7,
        ),
        (
            "T0-gamma (3 prior-season probes)",
            "t0gamma (3 prior-season probes)",
            PAL["chronos2"],
            "-",
            1.7,
        ),
        (
            "Chronos-2 (3 prior-season probes)",
            "chronos2 (3 prior-season probes)",
            "#6B7280",
            "-.",
            1.5,
        ),
        ("DEC register", "DEC register (AC / elec share)", PAL["lightgbm_ifs"], ":", 1.8),
    ]

    for ax_i, (etype, title) in enumerate(
        (
            ("heatwave", "(a) Prospective 2025 Heatwave Qini (n=55)"),
            ("cold spell", "(b) Prospective 2025/26 Cold-Spell Qini (n=78)"),
        )
    ):
        ax = axes[ax_i]
        ax.axhline(0, color="#6B7280", lw=0.9, ls=":")
        sub = qc[qc["event_type"] == etype]
        s_sub = qs[qs["event_type"] == etype].set_index("rule")
        for c_name, s_name, col, ls, lw in rule_styles:
            gr = sub[sub["rule"] == c_name].sort_values("budget_frac")
            if gr.empty:
                continue
            pct_or = (
                float(s_sub.loc[s_name, "qini_pct_of_oracle"]) if s_name in s_sub.index else np.nan
            )
            pct_str = "0%" if abs(pct_or) < 0.5 else f"{pct_or:.0f}%"
            short = c_name.replace(" (actual 2025/26 surge)", "").replace(" (<2025)", "")
            lab = f"{short} ({pct_str})" if "Oracle" not in c_name else "Oracle (100%)"
            ax.plot(
                gr["budget_frac"] * 100.0, gr["qini_gain_pp"], color=col, ls=ls, lw=lw, label=lab
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("Share of sites screened (%)")
        ax.set_ylabel("Cumulative Qini gain above random (pp/site)")
        ax.set_xlim(0, 100)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(min(ymin, -0.4), ymax * 1.62)
        ax.legend(
            frameon=True, facecolor="white", framealpha=0.95, loc="upper left", fontsize=6.4, ncol=1
        )

    # (c) Strictly Prospective Pre-Event 3-Probe Screening (Held-Out 2025/26 Events)
    ax = axes[2]
    rows_c = [
        (
            "historical_events",
            "Earlier metered event history (<2025-06-01)",
            "Metered past events\n(<2025-06-01)",
        ),
        (
            "arx_hinge_slopes",
            "Debiased 2-hinge linear model (trained <2025-06-01)",
            "Debiased 2-hinge\nlinear (<2025)",
        ),
        (
            "timestral",
            "Immediate pre-season 3 probes (May-Jun / Oct-Nov 2025)",
            "Timestral\n(3 pre-season probes)",
        ),
        (
            "t0gamma",
            "Prior-season frozen 3 probes (Summer 24 / Winter 24-25)",
            "T0-gamma\n(3 prior-season probes)",
        ),
        (
            "t0gamma",
            "Immediate pre-season 3 probes (May-Jun / Oct-Nov 2025)",
            "T0-gamma\n(3 pre-season probes)",
        ),
        (
            "timestral",
            "Prior-season frozen 3 probes (Summer 24 / Winter 24-25)",
            "Timestral\n(3 prior-season probes)",
        ),
        (
            "chronos2",
            "Prior-season frozen 3 probes (Summer 24 / Winter 24-25)",
            "Chronos-2\n(3 prior-season probes)",
        ),
        (
            "chronos2",
            "Immediate pre-season 3 probes (May-Jun / Oct-Nov 2025)",
            "Chronos-2\n(3 pre-season probes)",
        ),
    ]
    hw_p = pr[pr["event_type"] == "heatwave"].set_index(["model", "protocol"])
    cs_p = pr[pr["event_type"] == "cold spell"].set_index(["model", "protocol"])
    y_pos = np.arange(len(rows_c))[::-1]
    h = 0.36
    hw_r = [float(hw_p.loc[(m, p), "pearson_r"]) for m, p, _ in rows_c]
    cs_r = [float(cs_p.loc[(m, p), "pearson_r"]) for m, p, _ in rows_c]
    short_c = [lbl for _, _, lbl in rows_c]

    ax.axvline(0, color="#111827", lw=0.8)
    ax.axhline(5.5, color="#9CA3AF", lw=0.9, ls=":")
    ax.barh(
        y_pos + h / 2, hw_r, height=h, color=PAL["riser"], label="Heatwaves (55 sites, 15 trusts)"
    )
    ax.barh(
        y_pos - h / 2,
        cs_r,
        height=h,
        color=PAL["t0gamma"],
        label="Cold spells (78 sites, 17 trusts)",
    )
    for yi, rh, rc in zip(y_pos, hw_r, cs_r):  # noqa: B905
        ax.text(
            max(rh, 0) + 0.015,
            yi + h / 2,
            f"{rh:.2f}",
            va="center",
            fontsize=6.9,
            color=PAL["riser"],
            fontweight="bold",
        )
        ax.text(
            max(rc, 0) + 0.015,
            yi - h / 2,
            f"{rc:.2f}",
            va="center",
            fontsize=6.9,
            color=PAL["t0gamma"],
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_c, fontsize=7.2)
    ax.set_xlim(0.0, 0.96)
    ax.set_ylim(-0.6, len(rows_c) + 0.75)
    ax.set_xlabel("Strictly prospective Pearson r on held-out 2025/26 surges")
    ax.set_title("(c) Strictly Pre-Event 3-Probe Audit", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper right", fontsize=6.7)

    fig.suptitle(
        "Strictly Prospective Exposure Screening (Held-Out 2025/26 Events) & Pre-Event 3-Probe Audit",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "fig5_policy_targeting_qini", sidecar=pr)


# --------------------------------------------------------------------------- #
# Figure 6: National Retrofit Evaluation (AIPW) & 631-Site Estate Policy Simulator
# --------------------------------------------------------------------------- #


def plot_fig6() -> None:
    dr = pd.read_csv(P2_DIR / "eric_dr_retrofits.csv")
    sc = pd.read_csv(P2_DIR / "national_policy_scenarios.csv")
    chp = pd.read_csv(P2_DIR / "chp_retirement_risk.csv").iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.1))
    plt.subplots_adjust(wspace=0.34)

    # (a) Cross-Fitted AIPW + Exact Entropy-Balanced DR (SMD<0.001) + Size Split & Pre-Trend Placebo
    eb_bal = pd.read_csv(P2_DIR / "eric_balance_sensitivity.csv")
    eb_dr = eb_bal[eb_bal["estimator"].str.startswith("Entropy-Balanced DR")].set_index("outcome")
    ax = axes[0]
    pick = [
        ("Heat Pumps (new/expanded)", "gas_pct", "HP → Gas (all 44)", PAL["t0gamma"]),
        ("SIZE_SMALL", "gas_small", "HP → Gas (<5k m², n=16)", "#0284C7"),
        ("SIZE_LARGE", "gas_large", "HP → Gas (≥5k m², n=28)", "#64748B"),
        ("PLACEBO_PRE", "gas_pre", "HP Pre-trend (23→24, n=16)", "#9CA3AF"),
        ("Heat Pumps (new/expanded)", "elec_pct", "HP → Electricity (all 44)", PAL["t0gamma"]),
        (
            "Heat Pumps (new/expanded)",
            "total_energy_pct",
            "HP → Total Energy (all 44)",
            PAL["t0gamma"],
        ),
        ("Heat Pumps (new/expanded)", "co2_2030_pct", "HP → CO₂ 2030 (all 44)", PAL["t0gamma"]),
        (
            "Rooftop Solar PV (>1 MWh added)",
            "elec_pct",
            "Solar PV → Grid Elec (n=111)",
            PAL["chronos2"],
        ),
        (
            "Major LED Upgrade (+25pp from <=75%)",
            "elec_pct",
            "LED Upgrade → Elec (n=315)",
            PAL["timestral"],
        ),
    ]
    extra_aud = {
        "SIZE_SMALL": (-53.7, -73.7, -18.9),
        "SIZE_LARGE": (-10.7, -31.5, +8.5),
        "PLACEBO_PRE": (+2.8, -12.3, +17.4),
    }
    ax.axvline(0, color="#111827", lw=1.0, ls="--")
    y_pos = np.arange(len(pick))[::-1]
    labels = []
    for idx_r, (iv, oc, lab, col) in enumerate(pick):
        yi = y_pos[idx_r]
        labels.append(lab)
        if iv in extra_aud:
            att, lo, hi = extra_aud[iv]
            ax.errorbar(
                att,
                yi,
                xerr=[[max(att - lo, 0)], [max(hi - att, 0)]],
                fmt="D",
                color=col,
                ecolor=col,
                elinewidth=1.8,
                capsize=3.5,
                ms=5.4,
            )
            ax.text(
                att + ((hi - att) + 2.0 if att >= 0 else -(att - lo) - 2.0),
                yi,
                f"{att:+.1f}%",
                va="center",
                ha="left" if att >= 0 else "right",
                fontsize=7.0,
                fontweight="bold",
                color=col,
            )
            continue
        r = dr[(dr["intervention"] == iv) & (dr["outcome"] == oc)].iloc[0]
        att = float(r["att_pct"])
        le = float(r["att_pct"] - r["att_lo_pct"])
        he = float(r["att_hi_pct"] - r["att_pct"])
        has_eb = iv.startswith("Heat Pumps") and oc in eb_dr.index
        y_aipw = yi + (0.14 if has_eb else 0.0)
        ax.errorbar(
            att,
            y_aipw,
            xerr=[[max(le, 0)], [max(he, 0)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=3.2,
            ms=5.0,
            alpha=0.55 if has_eb else 0.95,
            label="Cross-fitted AIPW (SMD=0.21)" if idx_r == 0 else None,
        )
        if has_eb:
            re = eb_dr.loc[oc]
            e_att = float(re["att_pct"])
            e_le = float(re["att_pct"] - re["ci95_lo_pct"])
            e_he = float(re["ci95_hi_pct"] - re["att_pct"])
            ax.errorbar(
                e_att,
                yi - 0.14,
                xerr=[[max(e_le, 0)], [max(e_he, 0)]],
                fmt="s",
                color="#111827",
                ecolor="#111827",
                elinewidth=1.9,
                capsize=3.5,
                ms=5.3,
                label="Entropy-Bal. DR (SMD<0.001)" if idx_r == 0 else None,
            )
            ax.text(
                e_att + (e_he + 2.0 if e_att >= 0 else -e_le - 2.0),
                yi - 0.14,
                f"{e_att:+.1f}%",
                va="center",
                ha="left" if e_att >= 0 else "right",
                fontsize=7.0,
                fontweight="bold",
                color="#111827",
            )
        else:
            ax.text(
                att + (he + 2.0 if att >= 0 else -le - 2.0),
                y_aipw,
                f"{att:+.1f}%",
                va="center",
                ha="left" if att >= 0 else "right",
                fontsize=7.0,
                fontweight="bold",
                color=col,
            )
    ax.axhline(4.5, color="#D1D5DB", lw=0.8, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel("ATT / DiD (%, 95% CI)")
    ax.set_title("(a) Realised NHS Retrofits & Audit Splits", loc="left")
    ax.set_xlim(-100, 36)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower left", fontsize=6.4)

    # (b) 631-Site English NHS Estate 3-Tier Storage / Grid Bottleneck Simulator (5 crisp scenarios)
    ax = axes[1]
    keep_sc = [
        "Present climate (2023/24)",
        "1-in-20 Design Winter",
        "+4 C Warmer Climate (100% HP)",
        "Hybrid 70% HP (1-in-20 Winter)",
        "Hybrid 60% HP (1-in-20 Winter)",
    ]
    short_sc = [
        "Present\n(100% HP)",
        "1-in-20\n(100% HP)",
        "+4 °C\n(100% HP)",
        "Hybrid 70%\n(1-in-20)",
        "Hybrid 60%\n(1-in-20)",
    ]
    sub_sc = sc.set_index("scenario").loc[keep_sc]
    x = np.arange(len(keep_sc))
    n_tot = sub_sc["n_sites"].to_numpy(dtype=float)
    p_ok = 100.0 * sub_sc["sites_within_capacity"].to_numpy() / n_tot
    p_bat = 100.0 * sub_sc["sites_battery_le_2h"].to_numpy() / n_tot
    p_thm = 100.0 * sub_sc["sites_thermal_2_24h"].to_numpy() / n_tot
    p_grd = 100.0 * sub_sc["sites_grid_upgrade"].to_numpy() / n_tot

    ax.bar(x, p_ok, width=0.62, color=PAL["ok"], label="Within grid capacity")
    ax.bar(x, p_bat, width=0.62, bottom=p_ok, color=PAL["bat"], label="≤2h battery / peak-shave")
    ax.bar(x, p_thm, width=0.62, bottom=p_ok + p_bat, color=PAL["thm"], label="2–24h thermal store")
    ax.bar(
        x,
        p_grd,
        width=0.62,
        bottom=p_ok + p_bat + p_thm,
        color=PAL["grid"],
        label=">24h DNO grid upgrade",
    )

    for xi, (gas_p, ex_mw) in enumerate(
        zip(sub_sc["annual_gas_displaced_pct"], sub_sc["total_excess_mw"])  # noqa: B905
    ):
        ax.text(
            xi,
            102.0,
            f"{ex_mw:.0f} MW\n({gas_p:.0f}% gas)",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color="#111827",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_sc, fontsize=7.8)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Share of 631 English NHS sites (%)")
    ax.set_title("(b) 631-Site Grid Tiers & Hybrid Sizing", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower right", fontsize=7.1)

    # (c) National CHP Retirement Coincidence Range & Hybrid Relief
    chp_aud = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "audit_2026_12" / "paper2_chp_coincidence_audit.csv"
    )
    ax = axes[2]
    categories = [
        "CHP sites\nover cap\ntoday",
        "CHP retire\n(emp. CF\n+ range)",
        "631 sites\n100% HP\n(1-in-20)",
        "631 sites\nHybrid 60%\n(1-in-20)",
    ]
    pct_today = float(
        chp_aud[chp_aud["coincidence_assumption"].str.startswith("0%")]["pct_over_cap"].iloc[0]
    )
    pct_cf = float(
        chp_aud[chp_aud["coincidence_assumption"].str.startswith("Empirical")]["pct_over_cap"].iloc[
            0
        ]
    )
    mw_cf = float(
        chp_aud[chp_aud["coincidence_assumption"].str.startswith("Empirical")][
            "grid_shortfall_mw"
        ].iloc[0]
    )
    pct_ret_hi = float(
        chp_aud[chp_aud["coincidence_assumption"].str.startswith("100%")]["pct_over_cap"].iloc[0]
    )
    pct_100 = float(
        sc.set_index("scenario").loc["1-in-20 Design Winter", "pct_sites_over_capacity"]
    )
    pct_60 = float(
        sc.set_index("scenario").loc["Hybrid 60% HP (1-in-20 Winter)", "pct_sites_over_capacity"]
    )
    vals = [pct_today, pct_cf, pct_100, pct_60]
    cols_c = [PAL["ok"], PAL["chp"], PAL["grid"], PAL["t0gamma"]]
    x_c = np.arange(len(categories))
    bars = ax.bar(x_c, vals, color=cols_c, width=0.54)  # noqa: F841
    # Coincidence range error bar on CHP retirement: [0% coincidence=10.5%, 100% nameplate=53.9%]
    ax.errorbar(
        [1],
        [pct_cf],
        yerr=[[pct_cf - pct_today], [pct_ret_hi - pct_cf]],
        fmt="none",
        ecolor="#111827",
        elinewidth=1.8,
        capsize=5,
        zorder=6,
    )
    ax.text(
        0,
        pct_today + 1.6,
        f"{pct_today:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
    )
    ax.text(
        1,
        pct_ret_hi + 1.6,
        f"{pct_cf:.1f}%\n[{pct_today:.0f}–{pct_ret_hi:.0f}%]",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=PAL["chp"],
    )
    ax.text(
        2,
        pct_100 + 1.6,
        f"{pct_100:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
    )
    ax.text(
        3, pct_60 + 1.6, f"{pct_60:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold"
    )
    ax.set_xticks(x_c)
    ax.set_xticklabels(categories, fontsize=7.6)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Share of sites exceeding connection capacity (%)")
    ax.set_title("(c) CHP Retirement Range & Hybrid Relief", loc="left")
    ax.text(
        0.04,
        0.96,
        f"Active CHP estate (2025/26): n = {int(chp['n_chp_sites_total_2025_26'])} sites ({chp['total_chp_elec_capacity_mw']:.0f} MW)\n"
        f"Empirical CHP CF: median 0.66 (mean 0.59)\n"
        f"Shortfall @ emp. CF: {mw_cf:.0f} MW (range 11–{chp['total_grid_shortfall_on_chp_retirement_mw']:.0f} MW)\n"
        f"631-site sample covers 62% of non-CHP NHS gas",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
    )

    fig.suptitle(
        "National English NHS Empirical Retrofit Evidence (n = 2,642) and Decarbonisation Headroom Policy (n = 631 + 161 CHP)",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "fig6_national_retrofit_policy", sidecar=sc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()
    _setup_rc()
    if args.part in ("1", "all"):
        plot_fig1()
        plot_fig2()
        plot_fig3()
    if args.part in ("2", "all"):
        plot_fig4()
        plot_fig5()
        plot_fig6()


if __name__ == "__main__":
    main()
