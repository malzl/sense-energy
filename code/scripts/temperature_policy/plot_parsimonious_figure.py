"""Generate Paper 1 Operational Temperature-Binned Ladder & Calibration Figure (fig_p1_ladder_and_calibration).

3-panel publication figure (vector PDF, 600 DPI PNG, _data.csv sidecar; zero site codes):
  (a) Strict Operational (data_lag_periods = 1, leak-free archived-IFS CQR) Non-CHP (n = 79)
      pooled nMAE (%) binned across multi-day temperature bins (dedicated 6-day Cold Spells ~0.5 C
      plus 6 multi-day PoC bins 2-6, 6-10, 10-14, 14-18, 18-22, >22 C — excluding the n=1
      2026-01-02 post-New-Year's PoC stride artifact!).
  (b) Leak-Free Archived-IFS Regime-CQR: 80% Coverage vs. Sharpness (before -> after CQR)
      on Met Office Heatwaves (Non-CHP, n = 79) under strict lag = 1 operational inputs.
  (c) Cure of the 6-Week In-Context Regime Flip: Cool vs Warm 6w context counterfactual shifts at
      dT = +16 C for raw Chronos-2 / T0-gamma / LightGBM vs Parsimonious ARX-Hinge & ARX-Hinge + Chronos-2.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sense_energy.config import PROJECT_ROOT

P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
PAR_DIR = P1_DIR / "parsimonious"
OP_DIR = P1_DIR / "operational_audit"
AUD_DIR = PROJECT_ROOT / "code" / "reports" / "audit_2026_12"
FIG_DIR = PROJECT_ROOT / "code" / "reports" / "figures" / "temperature_policy"

PAL = {
    "cold": "#0072B2",
    "heat": "#D55E00",
    "c2": "#E69F00",
    "lgb": "#CC79A7",
    "arx": "#009E73",
    "t0": "#0072B2",
    "ts": "#6B7280",
}


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 7.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )

    tb = pd.read_csv(AUD_DIR / "paper1_temp_binned_lag1_scores.csv")
    e18 = pd.read_csv(PAR_DIR / "parsimonious_extreme18_scores.csv")
    op = (
        pd.read_csv(OP_DIR / "operational_audit" / "operational_lag1_cqr_scores.csv")
        if False
        else pd.read_csv(OP_DIR / "operational_lag1_cqr_scores.csv")
    )
    noc_op = op[op["site_set"] == "no_chp_79"]

    cf_raw = pd.read_csv(P1_DIR / "counterfactual_by_context_season.csv")
    cf_par = pd.read_csv(PAR_DIR / "parsimonious_cf_by_season.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1))
    plt.subplots_adjust(wspace=0.35)

    # ------------------------------------------------------------------ #
    # (a) Temperature-Binned Non-CHP nMAE (Multi-Day Bins + 6-Day Cold Spells)
    # ------------------------------------------------------------------ #
    ax = axes[0]
    poc_bins = ["2-6 C", "6-10 C", "10-14 C", "14-18 C", "18-22 C", ">22 C"]
    x_labels = [
        "Cold\n6d\n(0.5°C)",
        "2–6°C\n(15d)",
        "6–10°C\n(35d)",
        "10–14°C\n(30d)",
        "14–18°C\n(23d)",
        "18–22°C\n(13d)",
        ">22°C\n(4d)",
    ]
    x_idx = np.arange(len(x_labels))

    tb_noc = tb[(tb["site_set"] == "no_chp_79") & (tb["model"].str.endswith("_strict_cqr"))]
    e18_cs = e18[(e18["site_set"] == "no_chp_79") & (e18["event_type"] == "cold spell")].set_index(
        "model"
    )

    m_specs = [
        ("chronos2_ifs_lag1_strict_cqr", "chronos2_ifs", "Chronos-2 + IFS", PAL["c2"], "o", "-"),
        ("t0gamma_ifs_lag1_strict_cqr", "t0gamma_ifs", "T0-gamma + IFS", PAL["t0"], "^", "-"),
        ("timestral_ifs_lag1_strict_cqr", "timestral_ifs", "Timestral + IFS", PAL["ts"], "v", "-"),
        (
            "lightgbm_ifs_lag1_strict_cqr",
            "lightgbm_ifs_ifs",
            "LightGBM + IFS",
            PAL["lgb"],
            "P",
            "--",
        ),
        (
            "arx_hinge_ifs_lag1_strict_cqr",
            "arx_hinge_ifs",
            "ARX-Hinge (linear)",
            PAL["arx"],
            "s",
            ":",
        ),
    ]
    sidecar_rows = []
    for m_lag1, m_e18, lab, col, mk, ls in m_specs:
        sub = tb_noc[tb_noc["model"] == m_lag1].set_index("temp_bin")
        y_vals = [float(e18_cs.loc[m_e18, "nmae_pct"])] + [
            float(sub.loc[b, "nmae_pct"]) for b in poc_bins
        ]
        ax.plot(x_idx, y_vals, color=col, marker=mk, ls=ls, lw=1.9, ms=5.5, label=lab)
        for bl, yv in zip(["Cold_6d"] + poc_bins, y_vals):  # noqa: B905
            sidecar_rows.append({"model": lab, "temp_bin": bl, "nmae_pct": round(yv, 3)})

    ax.axvline(0.5, color="#9CA3AF", lw=0.9, ls=":")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, fontsize=7.0)
    ax.set_ylim(3.5, 11.4)
    ax.set_xlabel("Daily mean temperature bin (distinct calendar days)")
    ax.set_ylabel("Pooled nMAE (%) — Non-CHP (n = 79)")
    ax.set_title("(a) Binned Operational Accuracy (Multi-Day Bins)", loc="left")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.95, loc="upper left", fontsize=6.7, ncol=2
    )

    # ------------------------------------------------------------------ #
    # (b) Leak-Free Archived-IFS CQR: Coverage vs Sharpness on Heatwaves
    # ------------------------------------------------------------------ #
    ax = axes[1]
    ax.axvline(80.0, color="#111827", lw=1.1, ls="--", alpha=0.7)
    ax.axvspan(77.5, 82.5, color="#D1FAE5", alpha=0.45, label="80% ± 2.5pp target band")

    hw = noc_op[noc_op["regime"] == "met_heatwave"].set_index("model")
    pairs = [
        (
            "chronos2_ifs_lag1",
            "chronos2_ifs_lag1_strict_cqr",
            "Chronos-2 + IFS (lag=1)",
            PAL["c2"],
            "o",
        ),
        (
            "lightgbm_ifs_lag1",
            "lightgbm_ifs_lag1_strict_cqr",
            "LightGBM + IFS (lag=1)",
            PAL["lgb"],
            "P",
        ),
        (
            "arx_hinge_ifs_lag1",
            "arx_hinge_ifs_lag1_strict_cqr",
            "ARX-Hinge (lag=1)",
            PAL["arx"],
            "s",
        ),
        (
            "t0gamma_ifs_lag1",
            "t0gamma_ifs_lag1_strict_cqr",
            "T0-gamma + IFS (lag=1)",
            PAL["t0"],
            "^",
        ),
        (
            "timestral_ifs_lag1",
            "timestral_ifs_lag1_strict_cqr",
            "Timestral + IFS (lag=1)",
            PAL["ts"],
            "v",
        ),
    ]
    for m_raw, m_cqr, lab, col, mk in pairs:
        x0, y0 = float(hw.loc[m_raw, "cov80_pct"]), float(hw.loc[m_raw, "width80_pct"])
        x1, y1 = float(hw.loc[m_cqr, "cov80_pct"]), float(hw.loc[m_cqr, "width80_pct"])
        ax.scatter(x0, y0, marker=mk, s=55, facecolors="none", edgecolors=col, lw=1.6, zorder=4)
        ax.scatter(
            x1, y1, marker=mk, s=76, color=col, edgecolors="white", lw=0.7, label=lab, zorder=5
        )
        if np.hypot(x1 - x0, y1 - y0) > 0.6:
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.5, shrinkA=4, shrinkB=5),
            )

    ax.text(
        71.4,
        15.8,
        "Hollow: raw lag-1  →  Filled: leak-free IFS CQR",
        fontsize=7.0,
        style="italic",
        color="#374151",
    )
    ax.set_xlim(70.8, 83.2)
    ax.set_ylim(15.2, 27.6)
    ax.set_xlabel("Empirical 80% coverage on heatwaves (%)")
    ax.set_ylabel("Mean 80% interval width (% of demand)")
    ax.set_title("(b) Leak-Free Archived-IFS CQR (Lag = 1)", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper left", fontsize=6.7)

    # ------------------------------------------------------------------ #
    # (c) Cure of the In-Context Regime Flip (Warm vs Cool 6w Context at dT = +16 C)
    # ------------------------------------------------------------------ #
    ax = axes[2]
    ax.axhline(0, color="#111827", lw=1.0)
    m_c = [
        ("chronos2", "Chronos-2\n(0-shot)", cf_raw),
        ("t0gamma", "T0-gamma\n(0-shot)", cf_raw),
        ("lightgbm_ifs", "LightGBM\n(2y)", cf_raw),
        ("arx_hinge_ifs", "ARX-Hinge\n(linear)", cf_par),
        ("arx_hinge_plus_chronos2", "ARX-Hinge\n+ C2", cf_par),
    ]
    x = np.arange(len(m_c))
    w = 0.34
    cool_h, warm_h = [], []
    for mk, _, df_src in m_c:
        sub = df_src[(df_src["model"] == mk) & (df_src["delta_t"] == 16.0)].set_index("season_ctx")[
            "pct_mean"
        ]
        cool_h.append(float(sub.loc["cool_context"]))
        warm_h.append(float(sub.loc["warm_context"]))

    ax.bar(x - w / 2, cool_h, width=w, color=PAL["cold"], label="Cool 6w context (Oct/Dec/Apr)")
    ax.bar(x + w / 2, warm_h, width=w, color=PAL["heat"], label="Warm 6w context (Jun/Jul/Sep)")
    for xi, vc, vw in zip(x, cool_h, warm_h):  # noqa: B905
        ax.text(
            xi - w / 2,
            vc + (0.6 if vc >= 0 else -0.8),
            f"{vc:+.1f}%",
            ha="center",
            va="bottom" if vc >= 0 else "top",
            fontsize=6.9,
            fontweight="bold",
            color=PAL["cold"],
        )
        ax.text(
            xi + w / 2,
            vw + 0.6,
            f"{vw:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=PAL["heat"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _ in m_c], fontsize=7.5)
    ax.set_ylim(-9.0, 35.5)
    ax.set_ylabel("Predicted demand change at ΔT = +16 °C (%)")
    ax.set_title("(c) Eliminating Shoulder-Season Regime Flip", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper left", fontsize=7.0)

    fig.suptitle(
        "Temperature-Binned Operational Forecasting (Lag-1), Leak-Free Archived-IFS CQR, and Regime-Flip Cure",
        fontsize=11.3,
        fontweight="bold",
        y=1.02,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    name = "fig_p1_ladder_and_calibration"
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=600)
    plt.close(fig)
    pd.DataFrame(sidecar_rows).to_csv(FIG_DIR / f"{name}_data.csv", index=False)
    print(f"Saved {name} (.pdf, 600 DPI .png, _data.csv)")


if __name__ == "__main__":
    main()
