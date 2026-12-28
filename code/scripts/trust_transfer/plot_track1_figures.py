"""Generate publication-grade Track 1 forecasting figures (vector PDF, 600 dpi PNG, and CSV data).

Covers five core Track 1 exhibits built strictly from CPU/cached report artifacts (and
automatically incorporating covariate multi-TSFM / Chronos-2 latency outputs once available):
  1. fig_cqr_conditional_calibration  -- Donor CQR vs sym_donor diurnal/site coverage + causal range
  2. fig_copula_gsp_reconciliation    -- Schaake copula peak bias + probabilistic recon + NESO GSP
  3. fig_monthly_kva_and_latency      -- Daily-reset vs carried-SoC monthly kVA + quantile + latency
  4. fig_signal_vs_nulls              -- Forest plot of operational levers vs disciplined nulls
  5. fig_coldstart_onboarding         -- 2w-12w onboarding curves, unseen trusts/CHP, IFS vs ERA5

Usage:
    CUDA_VISIBLE_DEVICES="" nice -n 19 .venv/bin/python code/scripts/trust_transfer/plot_track1_figures.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sense_energy.config import REPORTS_DIR
from sense_energy.experiments.trust_transfer import (
    OUTPUT as TT_OUT,
)
from sense_energy.experiments.trust_transfer import (
    case_eligibility,
    load_transfer_panel,
    schedule,
)
from sense_energy.experiments.trust_transfer_models import (
    COV_QCOLS,
    COV_QUANTILES,
    QCOLS,
    QUANTILES,
    copula_trust_peaks,
)
from sense_energy.experiments.trust_transfer_pooled import (
    conditional_interval_diagnostics,
    cqr_interval_score,
    interval_score,
)
from sense_energy.visualization import style

OUT_DIR = REPORTS_DIR / "figures" / "track1"
FC_DIR = REPORTS_DIR / "foundation_comparison"
HIER_DIR = REPORTS_DIR / "poc_hierarchy"
FLEX_DIR = REPORTS_DIR / "flexibility"
RANGE_DIR = REPORTS_DIR / "forecast_range"

INK = "#1E2A30"
MUTED = "#5A676E"
GRID = "#DCE2E5"

PAL = {
    "chronos": "#0072B2",
    "chronos_ifs": "#56B4E9",
    "t0gamma": "#006E73",
    "timestral": "#B04B20",
    "lightgbm": "#009E73",
    "profile": "#7A7A7A",
    "direct": "#D55E00",
    "alert": "#D55E00",
    "amber": "#E69F00",
    "purple": "#CC79A7",
}


def _save(fig: plt.Figure, stem: str, data: pd.DataFrame | None = None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", transparent=False)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, facecolor="white")
    plt.close(fig)
    if data is not None:
        data.to_csv(OUT_DIR / f"{stem}_data.csv", index=False)
    print(f"Wrote {OUT_DIR / stem}.{{pdf,png}}", flush=True)


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, width=0.6, length=3)


def _panel_hdr(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(
        f"{letter}  {title}", loc="left", fontsize=9.2, fontweight="bold", color=INK, pad=8
    )


def _to_q_first(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.nlevels == 2 and "q50" in df.columns.get_level_values(1):
        sw = df.swaplevel(0, 1, axis=1).sort_index(axis=1)
        sw.columns.names = ["quantile", "site_code"]
        return sw
    return df


def _load_6w_tsfm_caches(
    panel, periods
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Load cached 6w quantile DataFrames (cal + test) for all available TSFMs."""
    kw = panel.actual * 2.0
    sites = list(kw.columns)
    origins = periods["calibrate"] + periods["test"]
    full_idx = kw.index[np.concatenate([o.target_pos for o in origins])]

    # Exact 6w local context mean scale aligned to full_idx
    vals = kw.to_numpy(dtype=float)
    smat = np.full((len(full_idx), len(sites)), np.nan, dtype=float)
    for i, o in enumerate(origins):
        s, e = o.history_start[6], o.history_stop
        with np.errstate(all="ignore"):
            mu = np.nanmean(vals[s:e], axis=0)
        smat[i * 48 : (i + 1) * 48] = mu[None, :]
    scale6 = pd.DataFrame(smat, index=full_idx, columns=sites)

    candidates = [
        ("Chronos-2", TT_OUT / "chronos2_6w.parquet"),
        ("Chronos-2 + IFS", TT_OUT / "chronos2_ifs_6w.parquet"),
        ("T0-gamma", FC_DIR / "t0gamma_6w.parquet"),
        ("T0-gamma + IFS", FC_DIR / "t0gamma_ifs_6w.parquet"),
        ("Timestral", FC_DIR / "timestral_6w.parquet"),
        ("Timestral + IFS", FC_DIR / "timestral_ifs_6w.parquet"),
    ]
    loaded: dict[str, pd.DataFrame] = {}
    for label, path in candidates:
        if path.exists():
            loaded[label] = _to_q_first(pd.read_parquet(path)).reindex(index=full_idx)
    return loaded, kw, scale6


def fig1_cqr_conditional_calibration(panel, periods, tsfm_6w, kw, scale6) -> None:
    """Figure 1: Conditional 80% coverage skew (sym_donor vs Donor CQR), site-level reliability,
    and whole-record non-crossing causal conformal tracking."""
    style.configure_matplotlib()
    sites = list(kw.columns)
    trust = panel.cohort.loc[sites, "trust_id"]
    cal_idx = kw.index[np.concatenate([o.target_pos for o in periods["calibrate"]])]
    test_idx = kw.index[np.concatenate([o.target_pos for o in periods["test"]])]
    y_cal = kw.loc[cal_idx, sites].to_numpy(dtype=float)
    y_test = kw.loc[test_idx, sites].to_numpy(dtype=float)
    sc_cal = scale6.loc[cal_idx, sites].to_numpy(dtype=float)
    sc_test = scale6.loc[test_idx, sites].to_numpy(dtype=float)

    rows = []
    site_cov_map: dict[str, np.ndarray] = {}
    # Evaluate up to the 3 core TSFMs (prefer +IFS if available, else univariate)
    models_plot = [
        ("Chronos-2 + IFS" if "Chronos-2 + IFS" in tsfm_6w else "Chronos-2", "Chronos-2"),
        ("T0-gamma + IFS" if "T0-gamma + IFS" in tsfm_6w else "T0-gamma", "T0-gamma"),
        ("Timestral + IFS" if "Timestral + IFS" in tsfm_6w else "Timestral", "Timestral"),
    ]
    for key, short in models_plot:
        if key not in tsfm_6w:
            continue
        wdf = tsfm_6w[key]
        q10_c = wdf["q10"].loc[cal_idx, sites].to_numpy(dtype=float)
        q50_c = wdf["q50"].loc[cal_idx, sites].to_numpy(dtype=float)
        q90_c = wdf["q90"].loc[cal_idx, sites].to_numpy(dtype=float)
        q10_t = wdf["q10"].loc[test_idx, sites].to_numpy(dtype=float)
        q50_t = wdf["q50"].loc[test_idx, sites].to_numpy(dtype=float)
        q90_t = wdf["q90"].loc[test_idx, sites].to_numpy(dtype=float)

        sym_lo, sym_hi = np.full_like(y_test, np.nan), np.full_like(y_test, np.nan)
        cqr_lo, cqr_hi = np.full_like(y_test, np.nan), np.full_like(y_test, np.nan)
        for g in trust.unique():
            dst = (trust == g).to_numpy()
            radius = interval_score(
                y_cal[:, ~dst],
                q50_c[:, ~dst],
                sc_cal[:, ~dst],
                y_test[:, dst],
                q50_t[:, dst],
                sc_test[:, dst],
            )[0]
            sym_lo[:, dst] = np.maximum(0.0, q50_t[:, dst] - radius * sc_test[:, dst])
            sym_hi[:, dst] = np.maximum(0.0, q50_t[:, dst] + radius * sc_test[:, dst])
            ec = cqr_interval_score(
                y_cal[:, ~dst],
                q10_c[:, ~dst],
                q90_c[:, ~dst],
                sc_cal[:, ~dst],
                y_test[:, dst],
                q10_t[:, dst],
                q90_t[:, dst],
                sc_test[:, dst],
            )
            cqr_lo[:, dst], cqr_hi[:, dst] = ec[6], ec[7]

        for cal_m, lo_a, hi_a in (
            ("Raw [q10, q90]", np.maximum(0.0, q10_t), np.maximum(0.0, q90_t)),
            ("sym_donor", sym_lo, sym_hi),
            ("Donor CQR", cqr_lo, cqr_hi),
        ):
            diag = conditional_interval_diagnostics(lo_a, hi_a, y_test, test_idx)
            rows.append({"model": short, "variant": key, "calibration": cal_m, **diag})
            if short == "Chronos-2":
                ok = np.isfinite(y_test) & np.isfinite(lo_a) & np.isfinite(hi_a)
                hits = ((y_test >= lo_a) & (y_test <= hi_a) & ok).sum(axis=0)
                cnt = ok.sum(axis=0)
                site_cov_map[cal_m] = 100.0 * hits[cnt > 0] / cnt[cnt > 0]

    df_cal = pd.DataFrame(rows)

    # Load whole-record non-crossing forecast_range coverage
    rcov_path = RANGE_DIR / "coverage.csv"
    df_rng = pd.read_csv(rcov_path) if rcov_path.exists() else pd.DataFrame()

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.6, 3.45), gridspec_kw={"width_ratios": [1.22, 0.95, 1.15]}
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.23, top=0.84, wspace=0.33)

    # Panel A: Night vs Workday conditional coverage across calibration methods (3 TSFMs)
    _panel_hdr(ax1, "A", "Diurnal coverage skew (121 sites, 6w)")
    cal_order = ["sym_donor", "Raw [q10, q90]", "Donor CQR"]
    y_pos = np.arange(len(cal_order))
    c_night, c_wday = "#0072B2", "#D55E00"
    ax1.axvline(80.0, color=MUTED, ls="--", lw=0.9, zorder=1)
    for idx_c, cm in enumerate(cal_order):
        sub = df_cal[df_cal["calibration"] == cm]
        # Plot Chronos-2 primary dot + open markers for T0-gamma & Timestral
        c_row = sub[sub["model"] == "Chronos-2"].iloc[0]
        ni = float(c_row["night_00_06_coverage_pct"])
        wd = float(c_row["workday_09_17_coverage_pct"])
        ax1.plot([wd, ni], [idx_c, idx_c], color="#8E9CA3", lw=2.2, zorder=2)
        ax1.scatter(
            wd, idx_c, color=c_wday, s=48, zorder=4, label="Workday 09–17" if idx_c == 0 else None
        )
        ax1.scatter(
            ni,
            idx_c,
            color=c_night,
            s=48,
            marker="s",
            zorder=4,
            label="Night 00–06" if idx_c == 0 else None,
        )
        for j_o, (_, orow) in enumerate(sub[sub["model"] != "Chronos-2"].iterrows()):
            dy = 0.16 if j_o == 0 else -0.16
            ax1.scatter(
                float(orow["workday_09_17_coverage_pct"]),
                idx_c + dy,
                facecolors="none",
                edgecolors=c_wday,
                s=22,
                lw=0.9,
                zorder=3,
            )
            ax1.scatter(
                float(orow["night_00_06_coverage_pct"]),
                idx_c + dy,
                facecolors="none",
                edgecolors=c_night,
                s=22,
                marker="s",
                lw=0.9,
                zorder=3,
            )
        pb = float(c_row["two_bound_pinball_pct_of_demand"])
        ax1.annotate(
            f"pb={pb:.2f}%",
            (94.5, idx_c),
            va="center",
            ha="left",
            fontsize=7.3,
            color=INK,
        )
    ax1.set_yticks(y_pos, ["sym_donor\n(constant)", "Raw TSFM\n[q10, q90]", "Adaptive\nDonor CQR"])
    ax1.set_xlim(54, 111.5)
    ax1.set_ylim(-0.55, 2.55)
    ax1.set_xlabel("Empirical 80% interval coverage (%)")
    ax1.text(
        0.02,
        0.97,
        "Filled: Chronos-2\nOpen: T0-γ, Timestral",
        transform=ax1.transAxes,
        va="top",
        fontsize=6.6,
        color=MUTED,
    )
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=2, frameon=False, fontsize=7.4
    )
    _clean_ax(ax1, "x")

    # Panel B: Cross-site coverage distribution (121 sites, Chronos-2)
    _panel_hdr(ax2, "B", "Site coverage reliability (Chronos-2)")
    ax2.axhline(80.0, color=MUTED, ls="--", lw=0.9, zorder=1)
    box_data = [
        site_cov_map["sym_donor"],
        site_cov_map["Raw [q10, q90]"],
        site_cov_map["Donor CQR"],
    ]
    bp = ax2.boxplot(
        box_data,
        positions=[0, 1, 2],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", lw=1.4),
        whiskerprops=dict(color=MUTED, lw=0.9),
        capprops=dict(color=MUTED, lw=0.9),
    )
    box_colors = [PAL["alert"], PAL["profile"], PAL["chronos"]]
    for patch, col in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
        patch.set_edgecolor(INK)
        patch.set_linewidth(0.7)
    rng = np.random.default_rng(7)
    for i, vals in enumerate(box_data):
        jit = rng.normal(0, 0.06, size=len(vals))
        ax2.scatter(i + jit, vals, s=7, color=INK, alpha=0.22, linewidths=0, zorder=3)
        sd = float(np.std(vals, ddof=1))
        ax2.text(i, 41.5, f"SD={sd:.1f}%", ha="center", fontsize=7.3, color=INK)
    ax2.set_xticks([0, 1, 2], ["sym_donor", "Raw", "Donor CQR"])
    ax2.set_ylim(37, 103)
    ax2.set_ylabel("Per-site 80% coverage (%)")
    _clean_ax(ax2, "y")

    # Panel C: Whole-record causal non-crossing conformal tracking across regimes
    _panel_hdr(ax3, "C", "Whole-record tracking (91 sites, 1,117 d)")
    if not df_rng.empty:
        avail_models = set(df_rng["model"].unique())
        m_pick = "chronos2_ifs" if "chronos2_ifs" in avail_models else sorted(avail_models)[0]
        sub_r = df_rng[df_rng["model"] == m_pick].copy()
        regimes = [
            ("all", "all", "All days"),
            ("day type", "bank holiday", "Bank hol."),
            ("event", "heatwave day", "Heatwave"),
            ("event", "cold spell day", "Cold spell"),
        ]
        methods_r = [
            ("model", "Raw model", PAL["profile"], "o"),
            ("rolling quantile", "Rolling 90d", PAL["amber"], "s"),
            ("quantile tracking", "Causal track.", PAL["chronos"], "^"),
        ]
        ax3.axhline(80.0, color=MUTED, ls="--", lw=0.9, zorder=1)
        x_reg = np.arange(len(regimes))
        offsets = [-0.20, 0.0, 0.20]
        all_lo = []
        for (m_key, m_lab, col, mk), dx in zip(methods_r, offsets, strict=True):
            ys, lo_e, hi_e = [], [], []
            for grp_c, grp_v, _ in regimes:
                sel = sub_r[
                    (sub_r["method"] == m_key)
                    & (sub_r["grouping"] == grp_c)
                    & (sub_r["group"] == grp_v)
                ]
                if not sel.empty:
                    r0 = sel.iloc[0]
                    y_val = float(r0["inside_pct"])
                    ys.append(y_val)
                    lo_e.append(max(0.0, y_val - float(r0["inside_lo"])))
                    hi_e.append(max(0.0, float(r0["inside_hi"]) - y_val))
                    all_lo.append(float(r0["inside_lo"]))
                else:
                    ys.append(np.nan)
                    lo_e.append(0.0)
                    hi_e.append(0.0)
            ax3.errorbar(
                x_reg + dx,
                ys,
                yerr=[lo_e, hi_e],
                fmt=mk,
                color=col,
                ms=4.8,
                lw=1.1,
                capsize=2.0,
                label=m_lab,
                zorder=4,
            )
        ax3.set_xticks(x_reg, [r[2] for r in regimes])
        ymin = max(48.0, min(all_lo) - 4.0) if all_lo else 55.0
        ax3.set_ylim(ymin, 86.0)
        ax3.set_ylabel("Inside 80% interval (%)")
        ax3.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            ncol=3,
            frameon=False,
            fontsize=7.2,
            columnspacing=0.8,
        )
    _clean_ax(ax3, "y")

    _save(fig, "fig_cqr_conditional_calibration", df_cal)


def fig2_copula_gsp_reconciliation(panel, periods, tsfm_6w, kw) -> None:
    """Figure 2: Schaake-copula coincident trust peak bias elimination, probabilistic coherent
    reconciliation CRPS across levels, and physical NESO GSP vs NHS red-band topology."""
    style.configure_matplotlib()
    sites = list(kw.columns)
    trust = panel.cohort.loc[sites, "trust_id"]
    test_origins = periods["test"]
    test_idx = kw.index[np.concatenate([o.target_pos for o in test_origins])]
    elig_test = case_eligibility(panel, test_origins, (6,))
    y_test = kw.loc[test_idx, sites]

    # Compute exact Bottom-Up vs Schaake Copula peak nMAE & aggregate bias across available 6w TSFMs
    peak_rows = []
    trust_ids = sorted(trust.unique())
    bu_obs_rows = []
    for o_i, o in enumerate(test_origins):
        sl = slice(o_i * 48, (o_i + 1) * 48)
        for tr in trust_ids:
            ts = [s for s in sites if trust[s] == tr]
            if not bool(elig_test.loc[o.target_day, ts].all()):
                continue
            yo = y_test.iloc[sl][ts]
            if yo.notna().all().all():
                bu_obs_rows.append(
                    (tr, pd.Timestamp(o.target_day), len(ts), float(yo.sum(axis=1).max()))
                )
    obs_df = pd.DataFrame(bu_obs_rows, columns=["trust", "day", "members", "obs_peak"])

    for label, wdf in tsfm_6w.items():
        if "+ IFS" in label:
            continue  # plot primary 3 TSFMs cleanly; include IFS if present via separate check below
        q50 = wdf["q50"].loc[test_idx, sites]
        # Build bottom-up peaks on exact matched eligible trust-days
        bu_vals = []
        for o_i, o in enumerate(test_origins):
            sl = slice(o_i * 48, (o_i + 1) * 48)
            for tr in trust_ids:
                ts = [s for s in sites if trust[s] == tr]
                if not bool(elig_test.loc[o.target_day, ts].all()):
                    continue
                fm = q50.iloc[sl][ts]
                if fm.notna().all().all():
                    bu_vals.append((tr, pd.Timestamp(o.target_day), float(fm.sum(axis=1).max())))
        bu_df = obs_df.merge(
            pd.DataFrame(bu_vals, columns=["trust", "day", "pred_peak"]), on=["trust", "day"]
        )
        avail_q = set(wdf.columns.get_level_values(0).unique())
        use_7q = set(COV_QCOLS).issubset(avail_q)
        cop_df = copula_trust_peaks(
            kw,
            wdf.loc[test_idx],
            trust,
            test_origins,
            elig_test,
            weeks=6,
            q_cols=COV_QCOLS if use_7q else QCOLS,
            q_levels=COV_QUANTILES if use_7q else QUANTILES,
            method_name=f"{label}_copula",
        )
        cop_df["day"] = pd.to_datetime(cop_df["day"])
        cop_m = obs_df.merge(cop_df, on=["trust", "day"])

        for route_lbl, df_r, pcol in (
            ("Bottom-up sum(q50)", bu_df, "pred_peak"),
            ("Schaake copula", cop_m, "peak_kw"),
        ):
            nmae_all = (
                df_r.groupby("trust")
                .apply(
                    lambda g: (g[pcol] - g["obs_peak"]).abs().sum() / g["obs_peak"].sum(),  # noqa: B023
                    include_groups=False,
                )
                .mean()
                * 100
            )
            bias_all = 100.0 * (df_r[pcol].sum() - df_r["obs_peak"].sum()) / df_r["obs_peak"].sum()
            under_all = 100.0 * (df_r[pcol] < df_r["obs_peak"]).mean()
            cov80 = (
                100.0
                * (
                    (df_r["obs_peak"] >= df_r["peak_q10"]) & (df_r["obs_peak"] <= df_r["peak_q90"])
                ).mean()
                if "peak_q10" in df_r.columns
                else np.nan
            )
            peak_rows.append(
                {
                    "model": label,
                    "route": route_lbl,
                    "peak_nmae_pct": nmae_all,
                    "agg_bias_pct": bias_all,
                    "underpred_pct": under_all,
                    "cov80_pct": cov80,
                }
            )
    # Add Direct Peak 6w from trust_days.csv
    td_path = TT_OUT / "trust_days.csv"
    if td_path.exists():
        td = pd.read_csv(td_path)
        dp = td[td["method"] == "direct_peak_6w"]
        if not dp.empty:
            nmae_dp = (
                dp.groupby("trust")
                .apply(
                    lambda g: (
                        (g["predicted_peak_kw"] - g["actual_peak_kw"]).abs().sum()
                        / g["actual_peak_kw"].sum()
                    ),
                    include_groups=False,
                )
                .mean()
                * 100
            )
            bias_dp = (
                100.0
                * (dp["predicted_peak_kw"].sum() - dp["actual_peak_kw"].sum())
                / dp["actual_peak_kw"].sum()
            )
            peak_rows.append(
                {
                    "model": "Direct Peak",
                    "route": "Direct",
                    "peak_nmae_pct": nmae_dp,
                    "agg_bias_pct": bias_dp,
                    "underpred_pct": 100.0
                    * (dp["predicted_peak_kw"] < dp["actual_peak_kw"]).mean(),
                    "cov80_pct": np.nan,
                }
            )
    df_pk = pd.DataFrame(peak_rows)

    # Load probabilistic reconciliation & GSP topology
    df_prob = pd.read_csv(HIER_DIR / "reconciliation_probabilistic.csv")
    df_gsp = pd.read_csv(HIER_DIR / "gsp_topology_by_model.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]}
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.23, top=0.84, wspace=0.33)

    # Panel A: Peak Bias vs Peak nMAE (Arrow from Bottom-Up to Schaake Copula per TSFM)
    _panel_hdr(ax1, "A", "Coincident trust peaks: Jensen bias fix")
    ax1.axvline(0.0, color=MUTED, ls="--", lw=0.85, zorder=1)
    m_colors = {
        "Chronos-2": PAL["chronos"],
        "T0-gamma": PAL["t0gamma"],
        "Timestral": PAL["timestral"],
    }
    for m_name, col in m_colors.items():
        r_bu = df_pk[(df_pk["model"] == m_name) & (df_pk["route"] == "Bottom-up sum(q50)")]
        r_cp = df_pk[(df_pk["model"] == m_name) & (df_pk["route"] == "Schaake copula")]
        if r_bu.empty or r_cp.empty:
            continue
        x0, y0 = float(r_bu["agg_bias_pct"].iloc[0]), float(r_bu["peak_nmae_pct"].iloc[0])
        x1, y1 = float(r_cp["agg_bias_pct"].iloc[0]), float(r_cp["peak_nmae_pct"].iloc[0])
        ax1.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=4, shrinkB=5),
            zorder=3,
        )
        ax1.scatter(x0, y0, facecolors="white", edgecolors=col, s=46, lw=1.3, zorder=4)
        ax1.scatter(x1, y1, color=col, s=50, zorder=5, label=m_name)
    r_dp = df_pk[df_pk["model"] == "Direct Peak"]
    if not r_dp.empty:
        ax1.scatter(
            float(r_dp["agg_bias_pct"].iloc[0]),
            float(r_dp["peak_nmae_pct"].iloc[0]),
            color=PAL["direct"],
            marker="D",
            s=42,
            zorder=5,
            label="Direct Peak",
        )
    ax1.text(-13.4, 13.1, "Bottom-up\nsum(q50)\n(open)", fontsize=7.0, color=MUTED)
    ax1.text(-5.9, 9.45, "Schaake copula\n(filled)", fontsize=7.0, color=INK)
    ax1.set_xlim(-14.5, 1.5)
    ax1.set_ylim(9.05, 16.8)
    ax1.set_xlabel("Aggregate coincident peak bias (%)")
    ax1.set_ylabel("Trust peak size nMAE (%)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=False, fontsize=7.2)
    _clean_ax(ax1, "both")

    # Panel B: Coherent Probabilistic Reconciliation nCRPS across 5 levels (Chronos-2 + IFS)
    _panel_hdr(ax2, "B", "Probabilistic reconciliation (Chronos-2+IFS)")
    lvl_order = ["meter", "site", "trust", "region", "total"]
    lvl_lbls = ["Meter", "Site", "Trust", "Region", "National"]
    sub_p = df_prob[df_prob["model"] == "chronos2_ifs"]
    recon_specs = [
        ("base", "Base (incoherent)", "#000000", "--", "o"),
        ("bottom_up", "Bottom-up", PAL["profile"], "-", "s"),
        ("wls_var", "WLS (variance)", PAL["chronos"], "-", "^"),
        ("mint_shrink", "MinT (shrinkage)", PAL["direct"], ":", "D"),
    ]
    xs = np.arange(len(lvl_order))
    for mth, lab, col, ls, mk in recon_specs:
        d_m = sub_p[sub_p["method"] == mth].set_index("level").reindex(lvl_order)
        ax2.plot(
            xs,
            100.0 * d_m["ncrps_q"].to_numpy(),
            color=col,
            ls=ls,
            marker=mk,
            ms=4.3,
            lw=1.35,
            label=lab,
        )
    ax2.set_xticks(xs, lvl_lbls)
    ax2.set_ylabel("Normalised CRPS (% of mean load)")
    ax2.set_xlabel("Hierarchy level")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=False, fontsize=7.1)
    _clean_ax(ax2, "y")

    # Panel C: Physical NESO GSP Zones vs NHS Administrative Regions (Red-band coincident peak nMAE)
    _panel_hdr(ax3, "C", "Physical NESO GSP vs NHS regions")
    m_order = ["lightgbm_ifs", "timesfm3_ifs", "timestral_ifs", "t0gamma_ifs", "chronos2_ifs"]
    m_lbls = ["LGBM", "TFM3", "Timest.", "T0-γ", "Chronos-2"]
    xm = np.arange(len(m_order))
    gsp_red, reg_red = [], []
    for mk in m_order:
        s_m = df_gsp[df_gsp["model"] == mk]
        # Demand- or site-equal median/mean across zones with >= 2 sites (multi-site coincidence!)
        g_sub = s_m[(s_m["topology"] == "gsp") & (s_m["n_sites"] >= 2)]
        r_sub = s_m[(s_m["topology"] == "region") & (s_m["n_sites"] >= 2)]
        gsp_red.append(100.0 * float(g_sub["red_band_peak_nmae"].mean()))
        reg_red.append(100.0 * float(r_sub["red_band_peak_nmae"].mean()))
    w_bar = 0.34
    ax3.bar(xm - w_bar / 2, gsp_red, width=w_bar, color=PAL["chronos"], label="NESO GSP (≥2 sites)")
    ax3.bar(xm + w_bar / 2, reg_red, width=w_bar, color=PAL["amber"], label="NHS Region (≥2 sites)")
    ax3.set_xticks(xm, m_lbls, rotation=18, ha="right")
    ax3.set_ylabel("16:00–19:00 red-band peak nMAE (%)")
    ax3.set_ylim(0, max(max(gsp_red), max(reg_red)) * 1.38)
    ax3.text(
        0.04,
        0.95,
        "19 / 25 NHS trusts span\nmultiple physical GSPs",
        transform=ax3.transAxes,
        va="top",
        fontsize=7.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F4F7F8", ec=GRID, lw=0.7),
    )
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=1, frameon=False, fontsize=7.2)
    _clean_ax(ax3, "y")

    _save(fig, "fig_copula_gsp_reconciliation", df_pk)


def fig3_monthly_kva_and_latency() -> None:
    """Figure 3: Daily-reset illusion vs continuous carried-SoC monthly kVA capture + quantile
    recovery, 6w multi-TSFM + tabular cold-start battery capture, and real meter-latency decay."""
    style.configure_matplotlib()
    flex_s = json.loads((FLEX_DIR / "summary.json").read_text())
    mb = flex_s["monthly_billing_peak_2024_26"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.12, 1.15, 1.05]}
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.24, top=0.84, wspace=0.34)

    # Panel A: Daily-Reset q50 vs Carried-SoC Monthly Billing kVA (q50 vs q70)
    _panel_hdr(ax1, "A", "Daily-reset vs monthly billing kVA")
    cats = [
        "Daily reset\n(q50)",
        "Daily carried\n(q50)",
        "Monthly kVA\n(q50)",
        "Monthly kVA\n(q70)",
    ]
    vals = [
        mb["daily_reset_q50_capture_pct"],
        mb["daily_carried_leadgap_q50_capture_pct"],
        mb["monthly_kva_carried_q50_capture_pct"],
        mb["monthly_kva_carried_q70_capture_pct"],
    ]
    cols = [PAL["profile"], "#93A3AB", PAL["alert"], PAL["chronos"]]
    bars = ax1.bar(range(len(cats)), vals, color=cols, width=0.68, zorder=3)
    for b, v in zip(bars, vals, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 1.3,
            f"{v:.1f}%",
            ha="center",
            fontsize=7.6,
            color=INK,
        )
    ax1.annotate(
        f"+{vals[3] - vals[2]:.1f} pp\n(+{100 * (vals[3] / vals[2] - 1):.0f}% rel.)",
        xy=(3, vals[3] + 5.5),
        xytext=(2.35, 44.5),
        ha="center",
        fontsize=7.3,
        color=PAL["chronos"],
        arrowprops=dict(arrowstyle="-|>", color=PAL["chronos"], lw=1.0),
    )
    ax1.text(
        2.0,
        6.5,
        f"{mb['site_months_zero_cut_q50_pct']:.0f}%\n≤1% cut",
        ha="center",
        fontsize=6.7,
        color="white",
        fontweight="bold",
    )
    ax1.text(
        3.0,
        6.5,
        f"{mb['site_months_zero_cut_q70_pct']:.0f}%\n≤1% cut",
        ha="center",
        fontsize=6.7,
        color="white",
        fontweight="bold",
    )
    ax1.text(
        0.97,
        0.97,
        f"Measured PF: {mb['sites_measured_reactive_pf']}/{mb['sites_total_eval']} sites\n(median PF={mb['median_peak_power_factor']:.3f})",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color=MUTED,
    )
    ax1.set_xticks(range(len(cats)), cats, fontsize=7.2)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Attainable peak cut captured (%)")
    _clean_ax(ax1, "y")

    # Panel B: 6-week Cold-Start Battery Capture across All Model Families (121 sites, 23 trusts)
    _panel_hdr(ax2, "B", "Cold-start 6w battery capture (121 sites)")
    # Pull matched 6w scores from transfer_summary + tabular_transfer + historical ceiling
    hc = json.loads((TT_OUT / "historical_battery_ceiling.json").read_text())
    h6 = next(r for r in hc if r["history_weeks"] == 6)
    ft_sum = pd.read_csv(FC_DIR / "transfer_summary.csv")
    ft6 = ft_sum[
        (ft_sum["scope"] == "all") & (ft_sum["metric"] == "battery_captured_pct")
    ].set_index("method")
    tab_sum = pd.read_csv(REPORTS_DIR / "tabular_transfer" / "summary.csv")
    tab6 = tab_sum[
        (tab_sum["scope"] == "all") & (tab_sum["metric"] == "battery_captured_pct")
    ].set_index("method")

    b_entries = [
        ("Historical ceiling", h6["historical_capture_pct"], np.nan, np.nan, PAL["profile"]),
        (
            "Local profile",
            float(ft6.loc["profile_6w", "estimate"]),
            float(ft6.loc["profile_6w", "lo"]),
            float(ft6.loc["profile_6w", "hi"]),
            "#9FAAB0",
        ),
        (
            "Pooled LightGBM",
            float(ft6.loc["pooled_gbm_6w", "estimate"]),
            float(ft6.loc["pooled_gbm_6w", "lo"]),
            float(ft6.loc["pooled_gbm_6w", "hi"]),
            PAL["lightgbm"],
        ),
        (
            "Kumo Tabular",
            float(tab6.loc["kumo_6w", "estimate"]),
            float(tab6.loc["kumo_6w", "lo"]),
            float(tab6.loc["kumo_6w", "hi"]),
            PAL["amber"],
        ),
        (
            "Causilo 1.5",
            float(tab6.loc["causilo_6w", "estimate"]),
            float(tab6.loc["causilo_6w", "lo"]),
            float(tab6.loc["causilo_6w", "hi"]),
            PAL["purple"],
        ),
        (
            "Timestral",
            float(ft6.loc["timestral_6w", "estimate"]),
            float(ft6.loc["timestral_6w", "lo"]),
            float(ft6.loc["timestral_6w", "hi"]),
            PAL["timestral"],
        ),
        (
            "Chronos-2",
            float(ft6.loc["chronos_6w", "estimate"]),
            float(ft6.loc["chronos_6w", "lo"]),
            float(ft6.loc["chronos_6w", "hi"]),
            PAL["chronos"],
        ),
        (
            "T0-gamma",
            float(ft6.loc["t0gamma_6w", "estimate"]),
            float(ft6.loc["t0gamma_6w", "lo"]),
            float(ft6.loc["t0gamma_6w", "hi"]),
            PAL["t0gamma"],
        ),
    ]
    yb = np.arange(len(b_entries))
    for i, (lbl, est, lo, hi, col) in enumerate(b_entries):  # noqa: B007
        ax2.barh(i, est, height=0.62, color=col, alpha=0.88, zorder=3)
        if np.isfinite(lo) and np.isfinite(hi):
            ax2.plot([lo, hi], [i, i], color=INK, lw=1.1, zorder=4)
        ax2.text(
            max(est, hi if np.isfinite(hi) else est) + 0.8,
            i,
            f"{est:.1f}%",
            va="center",
            fontsize=7.2,
            color=INK,
        )
    ax2.set_yticks(yb, [e[0] for e in b_entries], fontsize=7.3)
    ax2.set_xlim(25, 57.5)
    ax2.set_xlabel("Attainable daily peak cut captured (%)")
    _clean_ax(ax2, "x")

    # Panel C: Real Meter-Delivery Latency Curve (strict original readings, 90 sites)
    _panel_hdr(ax3, "C", "Telemetry latency decay (strict readings)")
    lat_rows = []
    for m_lbl, fname, col, mk in (
        ("T0-gamma", FC_DIR / "t0gamma_meter_latency.json", PAL["t0gamma"], "^"),
        ("Timestral", FC_DIR / "timestral_meter_latency.json", PAL["timestral"], "s"),
    ):
        if fname.exists():
            d = json.loads(fname.read_text())
            hrs = [0, 24, 48]
            means = [d[f"strict_{h}h"]["mean"] for h in hrs]
            lo_ci = [d[f"strict_{h}h"]["95_site"][0] for h in hrs]
            hi_ci = [d[f"strict_{h}h"]["95_site"][1] for h in hrs]
            ax3.plot(hrs, means, color=col, marker=mk, ms=4.8, lw=1.5, label=m_lbl, zorder=4)
            ax3.fill_between(hrs, lo_ci, hi_ci, color=col, alpha=0.10, zorder=2)
            dy_lbl = -0.18 if m_lbl == "T0-gamma" else +0.16
            ax3.text(
                49.2,
                means[-1] + dy_lbl,
                f"+{means[-1] - means[0]:.1f} pp",
                va="center",
                fontsize=6.9,
                color=col,
                fontweight="bold",
            )
            for h, mn in zip(hrs, means, strict=True):
                lat_rows.append({"model": m_lbl, "lag_hours": h, "nmae_pct": mn})
    c2_lat = TT_OUT / "chronos2_meter_latency.json"
    if c2_lat.exists():
        d = json.loads(c2_lat.read_text())
        for key, lbl, col, ls in (
            ("chronos2_univariate", "Chronos-2", PAL["chronos"], "-"),
            ("chronos2_ifs", "Chronos-2 + IFS", PAL["chronos_ifs"], "--"),
        ):
            hrs = d["lags_hours"]
            means = [d[key][f"{h}h"]["mean"] for h in hrs]
            ax3.plot(hrs, means, color=col, ls=ls, marker="o", ms=4.6, lw=1.5, label=lbl, zorder=5)
            for h, mn in zip(hrs, means, strict=True):
                lat_rows.append({"model": lbl, "lag_hours": h, "nmae_pct": mn})
    ax3.set_xticks([0, 12, 24, 36, 48])
    ax3.set_xlim(-2.5, 61.0)
    ax3.set_xlabel("Meter delivery lag at 16:30 issue (h)")
    ax3.set_ylabel("Strict original-reading nMAE (%)")
    ax3.legend(loc="upper left", frameon=False, fontsize=7.3)
    _clean_ax(ax3, "y")

    data_out = pd.DataFrame(
        {
            "metric": [c.replace("\n", " ") for c in cats],
            "capture_pct": vals,
        }
    )
    _save(fig, "fig_monthly_kva_and_latency", data_out)


def fig4_signal_vs_nulls() -> None:
    """Figure 4: Forest plot comparing operational forecasting levers against disciplined nulls
    (paired delta-nMAE in percentage points with 95% confidence intervals)."""
    style.configure_matplotlib()
    # All values verified verbatim from results/experiments/ JSON & CSV outputs
    entries = [
        # (label, delta_pp, lo, hi, category)
        ("2h intraday refresh (CHP sites)", -6.56, -7.20, -5.92, "Operational lever"),
        ("Bank-holiday ratio rule (holidays)", -5.17, -8.21, -2.37, "Operational lever"),
        ("2h intraday refresh (all 91 sites)", -3.22, -3.40, -3.04, "Operational lever"),
        ("IFS weather + calendar (whole rec.)", -0.65, -1.07, -0.38, "Operational lever"),
        ("2w → 6w local history (121 sites)", -0.55, -0.70, -0.35, "Operational lever"),
        ("6w → 12w local history (121 sites)", -0.042, -0.216, +0.193, "Marginal / null"),
        ("Site identity in LGBM (+IFS)", -0.032, -0.174, +0.148, "Marginal / null"),
        ("Split ERA5/IFS weather channel", -0.029, -0.059, -0.002, "Marginal / null"),
        ("Degree-hour hinge channels (C2)", -0.014, -0.042, +0.012, "Marginal / null"),
        ("Attention steering (2× odds, C2)", +0.006, +0.002, +0.011, "Marginal / null"),
        ("Manual road traffic (1 km, 2025)", +0.024, -0.089, +0.126, "Marginal / null"),
        ("Catchment-weighted origin weather", +0.118, -0.031, +0.266, "Marginal / null"),
        ("WebTRIS strategic road traffic", +0.1452, +0.1042, +0.1857, "Marginal / null"),
        ("Same-day visitor footfall (43 sites)", +0.2532, +0.1170, +0.4758, "Marginal / null"),
    ]
    df = pd.DataFrame(entries, columns=["intervention", "delta_pp", "lo", "hi", "group"])

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(10.6, 4.35), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    fig.subplots_adjust(left=0.255, right=0.735, bottom=0.14, top=0.87, wspace=0.14)

    levers = df[df["group"] == "Operational lever"].reset_index(drop=True)
    nulls = df[df["group"] != "Operational lever"].reset_index(drop=True)

    # Left panel: Operational levers (wider negative scale)
    _panel_hdr(ax_l, "A", "Effective operational levers")
    ax_l.axvline(0.0, color=MUTED, ls="--", lw=0.9)
    yl = np.arange(len(levers))[::-1]
    for y, r in zip(yl, levers.itertuples(), strict=True):
        ax_l.plot([r.lo, r.hi], [y, y], color=PAL["chronos"], lw=1.7)
        ax_l.scatter(r.delta_pp, y, color=PAL["chronos"], s=44, zorder=4)
        ax_l.text(
            r.lo - 0.18,
            y,
            f"{r.delta_pp:+.2f}",
            va="center",
            ha="right",
            fontsize=7.3,
            color=PAL["chronos"],
        )
    ax_l.set_yticks(yl, levers["intervention"], fontsize=7.6)
    ax_l.set_xlim(-9.8, 0.7)
    ax_l.set_xlabel("Paired Δ nMAE (pp; negative = better)")
    _clean_ax(ax_l, "x")

    # Right panel: Zoomed view on marginal / disciplined nulls (labels outside right)
    _panel_hdr(ax_r, "B", "Disciplined nulls & marginal additions (zoomed)")
    ax_r.axvline(0.0, color=MUTED, ls="--", lw=0.9)
    yr = np.arange(len(nulls))[::-1]
    for y, r in zip(yr, nulls.itertuples(), strict=True):
        col = PAL["alert"] if r.lo > 0 else PAL["profile"]
        ax_r.plot([r.lo, r.hi], [y, y], color=col, lw=1.55)
        ax_r.scatter(r.delta_pp, y, color=col, s=38, zorder=4)
        lbl_val = f"{r.delta_pp:+.3f}" if abs(r.delta_pp) < 0.05 else f"{r.delta_pp:+.2f}"
        ax_r.text(r.hi + 0.03, y, lbl_val, va="center", ha="left", fontsize=7.1, color=INK)
    ax_r.set_yticks(yr, nulls["intervention"], fontsize=7.5)
    ax_r.yaxis.tick_right()
    ax_r.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.tick_params(axis="y", length=0, pad=5)
    ax_r.set_xlim(-0.28, 0.65)
    ax_r.set_xlabel("Paired Δ nMAE (pp; negative = better)")
    _clean_ax(ax_r, "x")

    _save(fig, "fig_signal_vs_nulls", df)


def fig5_coldstart_onboarding() -> None:
    """Figure 5: Cold-start onboarding learning curves (2w -> 6w -> 12w across 7 model families),
    hospital archetype / unseen-trust generalization at 6w, and 91-site PoC IFS vs ERA5 ceiling."""
    style.configure_matplotlib()
    tab_sum = pd.read_csv(REPORTS_DIR / "tabular_transfer" / "summary.csv")
    sub_df = pd.read_csv(FC_DIR / "transfer_subgroups.csv")
    add_df = pd.read_csv(FC_DIR / "transfer_additional_trusts.csv")
    poc_df = pd.read_csv(FC_DIR / "benchmark_site_pooled.csv").set_index("model")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.7, 3.55), gridspec_kw={"width_ratios": [1.18, 1.22, 1.05]}
    )
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.25, top=0.84, wspace=0.34)

    # Panel A: 2w -> 6w -> 12w site nMAE across all 7 model families (121 sites, 23 trusts)
    _panel_hdr(ax1, "A", "Cold-start onboarding (121 sites, 23 trusts)")
    s_all = tab_sum[(tab_sum["scope"] == "all") & (tab_sum["metric"] == "site_nmae_pct")].set_index(
        "method"
    )
    weeks = [2, 6, 12]
    xw = [0, 1, 2]
    curves = [
        ("t0gamma", "T0-gamma", PAL["t0gamma"], "-", "^"),
        ("chronos2", "Chronos-2", PAL["chronos"], "-", "o"),
        ("timestral", "Timestral", PAL["timestral"], "-", "s"),
        ("causilo", "Causilo 1.5", PAL["purple"], "--", "D"),
        ("kumo", "Kumo Tabular", PAL["amber"], "--", "v"),
        ("pooled_gbm", "Pooled LGBM", PAL["lightgbm"], ":", "P"),
        ("profile", "Local profile", PAL["profile"], ":", "x"),
    ]
    curve_rows = []
    for prefix, lbl, col, ls, mk in curves:
        ys = [float(s_all.loc[f"{prefix}_{w}w", "estimate"]) for w in weeks]
        ax1.plot(xw, ys, color=col, ls=ls, marker=mk, ms=4.5, lw=1.45, label=lbl, zorder=4)
        for w, yv in zip(weeks, ys, strict=True):
            curve_rows.append(
                {"panel": "A_onboarding", "model": lbl, "weeks": w, "site_nmae_pct": yv}
            )
    ax1.annotate(
        "Fixed-window\nseasonal drift",
        xy=(2.0, float(s_all.loc["profile_12w", "estimate"])),
        xytext=(0.75, 20.6),
        fontsize=6.9,
        color=MUTED,
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.85),
    )
    ax1.annotate(
        "TSFMs converge\nby 6 weeks",
        xy=(1.0, float(s_all.loc["t0gamma_6w", "estimate"])),
        xytext=(1.05, 10.65),
        fontsize=6.9,
        color=INK,
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.85),
    )
    ax1.set_xticks(xw, ["2 w", "6 w", "12 w"])
    ax1.set_ylim(9.8, 22.8)
    ax1.set_xlabel("Local target-site history budget")
    ax1.set_ylabel("Site load nMAE (%)")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.24),
        ncol=4,
        frameon=False,
        fontsize=6.4,
        columnspacing=0.45,
        handlelength=1.4,
        handletextpad=0.35,
    )
    _clean_ax(ax1, "y")

    # Panel B: Generalization across Hospital Archetypes & 4 Completely Unseen Trusts (6w)
    _panel_hdr(ax2, "B", "6w site nMAE by archetype & unseen trusts")

    def _sg_val(df_s: pd.DataFrame, grp: str | None, mth: str) -> float:
        sel = df_s[(df_s["metric"] == "site_nmae_pct") & (df_s["method"] == mth)]
        if grp is not None:
            sel = sel[sel["subgroup"] == grp]
        return float(sel["estimate"].iloc[0])

    regimes_b = [
        ("Community\n(n=23)", sub_df, "site use / community hospital or clinic"),
        ("Non-CHP\n(n=74)", sub_df, "no_CHP"),
        ("All sites\n(n=121)", None, None),
        ("4 unseen\ntrusts (23)", add_df, None),
        ("Acute\n(n=20)", sub_df, "site use / acute hospital"),
        ("CHP sites\n(n=20)", sub_df, "CHP"),
    ]
    yb = np.arange(len(regimes_b))
    for i, (rlab, df_src, gkey) in enumerate(regimes_b):  # noqa: B007
        if df_src is None:
            v_prof = float(s_all.loc["profile_6w", "estimate"])
            v_gbm = float(s_all.loc["pooled_gbm_6w", "estimate"])
            v_c2 = float(s_all.loc["chronos2_6w", "estimate"])
            v_t0 = float(s_all.loc["t0gamma_6w", "estimate"])
            v_tm = float(s_all.loc["timestral_6w", "estimate"])
        else:
            v_prof = _sg_val(df_src, gkey, "profile_6w")
            v_gbm = _sg_val(df_src, gkey, "pooled_gbm_6w")
            v_c2 = _sg_val(df_src, gkey, "chronos_6w")
            v_t0 = _sg_val(df_src, gkey, "t0gamma_6w")
            v_tm = _sg_val(df_src, gkey, "timestral_6w")
        ax2.plot([min(v_t0, v_c2, v_tm), v_prof], [i, i], color="#CBD5DA", lw=1.8, zorder=1)
        ax2.scatter(
            v_prof,
            i,
            color=PAL["profile"],
            marker="x",
            s=34,
            lw=1.3,
            zorder=3,
            label="Profile" if i == 0 else None,
        )
        ax2.scatter(
            v_gbm,
            i,
            color=PAL["lightgbm"],
            marker="s",
            s=36,
            zorder=4,
            label="Pooled LGBM" if i == 0 else None,
        )
        ax2.scatter(
            v_c2,
            i,
            color=PAL["chronos"],
            marker="o",
            s=40,
            zorder=5,
            label="Chronos-2" if i == 0 else None,
        )
        ax2.scatter(
            v_t0,
            i,
            color=PAL["t0gamma"],
            marker="^",
            s=40,
            zorder=6,
            label="T0-gamma" if i == 0 else None,
        )
        ax2.scatter(
            v_tm,
            i,
            facecolors="none",
            edgecolors=PAL["timestral"],
            marker="D",
            s=32,
            lw=1.0,
            zorder=5,
            label="Timestral" if i == 0 else None,
        )
        if i >= 3:
            gain = v_gbm - v_t0
            ax2.text(
                v_prof + 0.7,
                i,
                f"−{gain:.1f} pp vs GBM",
                va="center",
                fontsize=6.7,
                color=PAL["t0gamma"],
            )
    ax2.set_yticks(yb, [r[0] for r in regimes_b], fontsize=7.2)
    ax2.set_xlim(7.5, 42.5)
    ax2.set_xlabel("6-week site load nMAE (%)")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.24),
        ncol=3,
        frameon=False,
        fontsize=6.7,
        columnspacing=0.65,
    )
    _clean_ax(ax2, "x")

    # Panel C: Full 1,117-day 91-site PoC Weather Conditioning (Univariate vs +IFS vs +ERA5)
    _panel_hdr(ax3, "C", "Weather gain: IFS vs ERA5 (91 sites, 3 yr)")
    fams = [
        ("Chronos-2", "chronos2"),
        ("T0-gamma", "t0gamma"),
        ("Timestral", "timestral"),
        ("T0-beta", "t0beta"),
    ]
    xf = np.arange(len(fams))
    w_b = 0.25
    v_uni = [100.0 * float(poc_df.loc[k, "nmae"]) for _, k in fams]
    v_ifs = [100.0 * float(poc_df.loc[f"{k}_ifs", "nmae"]) for _, k in fams]
    v_era = [100.0 * float(poc_df.loc[f"{k}_era5", "nmae"]) for _, k in fams]
    ax3.bar(xf - w_b, v_uni, width=w_b, color=PAL["profile"], label="Univariate")
    ax3.bar(xf, v_ifs, width=w_b, color=PAL["chronos"], label="+IFS forecast")
    ax3.bar(xf + w_b, v_era, width=w_b, color=PAL["t0gamma"], alpha=0.85, label="+ERA5 ceiling")
    for xi, vu, vi in zip(xf, v_uni, v_ifs, strict=True):
        ax3.text(
            xi,
            max(vu, vi) + 0.08,
            f"{vi - vu:+.2f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=PAL["chronos"],
        )
    ax3.set_xticks(xf, [f[0] for f in fams], rotation=12, ha="right", fontsize=7.3)
    ax3.set_ylim(10.5, 13.0)
    ax3.set_ylabel("Pooled site nMAE (%)")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=6.9)
    _clean_ax(ax3, "y")

    _save(fig, "fig_coldstart_onboarding", pd.DataFrame(curve_rows))


def main() -> None:
    panel = load_transfer_panel()
    periods = schedule(panel)
    tsfm_6w, kw, scale6 = _load_6w_tsfm_caches(panel, periods)
    fig1_cqr_conditional_calibration(panel, periods, tsfm_6w, kw, scale6)
    fig2_copula_gsp_reconciliation(panel, periods, tsfm_6w, kw)
    fig3_monthly_kva_and_latency()
    fig4_signal_vs_nulls()
    fig5_coldstart_onboarding()
    print("ALL TRACK 1 FIGURES RENDERED.", flush=True)


if __name__ == "__main__":
    main()
