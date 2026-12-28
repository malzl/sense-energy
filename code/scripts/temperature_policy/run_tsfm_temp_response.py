"""Paper 1: Predicted Responses to Temperature & Temperature Extremes after Controlling for Other Factors.

Runs strictly on GPU 1 (CUDA_VISIBLE_DEVICES=1) and produces all structured empirical tables in
``code/reports/temperature_response_forecast/``:

Phase 1A: Full cached extreme-temperature forecast audit across all PoC models (nMAE, signed bias,
          16:00-20:00 peak nMAE & bias, nCRPS, 80% coverage, interval width) across temperature
          regimes, Met Office heatwaves, UKHSA cold spells, and site groups (inpatient / outpatient /
          CHP / cooling riser / heating-tail faller).
Phase 1B: Counterfactual temperature-response probing on 6 balanced non-holiday neutral weekday
          origins x 91 PoC sites x 9 temperature shifts dT in {-18, -14, -10, -6, 0, +4, +8, +12, +16} C
          (holding calendar, holidays, baseline context, price, NESO, wind strictly fixed; shifting
          d2m consistently to preserve RH without supersaturation) across:
            - Chronos-2 (zero-shot TSFM, GPU 1)
            - T0-gamma (zero-shot TSFM, GPU 1)
            - Timestral-209M (zero-shot TSFM, GPU 1)
            - LightGBM + IFS (trained PoC comparator, CPU)
            - LightGBM + IFS Heat (trained PoC heat-feature comparator, CPU)
          Outputs nonlinear curves, 24h diurnal profiles, uncertainty expansion, and site-by-site
          implied slopes vs controlled causal TWFE ground truth.
Phase 1C: Real 2025/26 extreme-event counterfactual attribution & solar radiation (ssrd) ablation
          on 18 core event days covering all 4 Met Office heatwaves (12 days) and both UKHSA cold
          spells (6 days) x 91 PoC sites, comparing:
            - ifs (operational weather forecast)
            - era5 (realised weather without solar)
            - era5_ssrd (realised weather + hourly ERA5 solar radiation)
            - neutral_15c (counterfactual neutral T_mean = 15 C holding all non-temperature factors fixed)
          Computes operational accuracy, 16:00-20:00 peak bias, 80% coverage, 2h battery peak
          shaving capture on heatwaves, and predicted vs observed extreme-event uplift.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sense_energy.analysis import weather_response as wr
from sense_energy.config import INTERIM_DIR, PROJECT_ROOT, load_config
from sense_energy.experiments import fm_covariates as fmc
from sense_energy.experiments import gbm, poc
from sense_energy.experiments.external import interpreter, to_grid
from sense_energy.experiments.features import Covariates, _holiday_set, build_rows, station_bias
from sense_energy.experiments.zero_shot import _to_array, contexts_for

# Safety check: never touch GPU 0
if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
    raise RuntimeError(
        f"Safety abort: run_tsfm_temp_response.py must run with CUDA_VISIBLE_DEVICES=1 "
        f"(got {os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
    )

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
CACHE_DIR = OUT_DIR / "cache"
POC_DIR = PROJECT_ROOT / "code" / "reports" / "poc"
WORKER = Path(__file__).parent / "tsfm_batch_worker.py"
CONFIG_PATH = "code/configs/experiments/poc.yaml"

DELTA_TEMPS = (-18.0, -14.0, -10.0, -6.0, 0.0, 4.0, 8.0, 12.0, 16.0)
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
PEAK_HOURS = (16, 17, 18, 19)  # 16:00-20:00 local clock
BOOTSTRAP_N = 500
SEED = 20261202

AUDIT_MODELS = [
    "seasonal_naive",
    "profile_quantiles",
    "sarima",
    "lightgbm",
    "lightgbm_era5",
    "lightgbm_ifs",
    "lightgbm_ifs_heat",
    "chronos2",
    "chronos2_era5",
    "chronos2_ifs",
    "t0gamma",
    "t0gamma_era5",
    "t0gamma_ifs",
    "timestral",
    "timestral_era5",
    "timestral_ifs",
    "timesfm3",
    "timesfm3_era5",
    "timesfm3_ifs",
    "tabpfn_ts",
    "tabpfn_ts_era5",
    "tabpfn_ts_ifs",
    "tirex2",
    "tirex2_era5",
    "tirex2_ifs",
    "t0beta",
    "t0beta_era5",
    "t0beta_ifs",
]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _site_metadata(panel: poc.Panel) -> pd.DataFrame:
    groups = wr.site_groups().rename("site_group")
    hf = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "heat_drivers" / "site_features.csv"
    ).set_index("site_code")
    sl = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "weather_heterogeneity" / "site_slopes.csv"
    )
    cdd = sl[sl["dose"] == "cdd20"].set_index("site_code")
    hdd = sl[sl["dose"] == "hdd14"].set_index("site_code")

    meta = pd.DataFrame(index=pd.Index(panel.sites, name="site_code"))
    meta["site_group"] = groups.reindex(meta.index).fillna("outpatient")
    meta["mean_kw"] = [float(panel.y_raw[s].mean()) for s in meta.index]
    meta["heat_sign"] = hf["sign"].reindex(meta.index)
    meta["heat_type"] = hf["type"].reindex(meta.index)
    meta["cooling_afternoon"] = (
        hf["cooling_afternoon"].reindex(meta.index).fillna(False).astype(bool)
    )
    meta["heating_tail"] = hf["heating_tail"].reindex(meta.index).fillna(False).astype(bool)
    meta["fe_heat_pct"] = hf["heat"].reindex(meta.index) * 100.0
    meta["fe_heat_se_pct"] = hf["heat_se"].reindex(meta.index) * 100.0
    meta["fe_hot_afternoon_pct"] = hf["hot_afternoon"].reindex(meta.index) * 100.0
    meta["fe_warm_night_pct"] = hf["warm_night"].reindex(meta.index) * 100.0
    meta["fe_cold_pct"] = hf["cold"].reindex(meta.index) * 100.0
    meta["fe_sun_pct"] = hf["sun"].reindex(meta.index) * 100.0
    meta["eb_heat_pct"] = cdd["posterior_pct"].reindex(meta.index)
    meta["eb_cold_pct"] = hdd["posterior_pct"].reindex(meta.index)

    def _resp_class(row: pd.Series) -> str:
        if row["site_group"] == "on-site CHP":
            return "on-site CHP"
        if row["heat_sign"] == "rises":
            return "cooling riser"
        if row["heat_sign"] == "falls":
            return "heating-tail faller"
        return "neutral / other"

    meta["response_class"] = meta.apply(_resp_class, axis=1)
    return meta


def _site_cluster_boot_ci(values_by_site: pd.Series, n_boot: int = BOOTSTRAP_N, seed: int = SEED):
    arr = values_by_site.dropna().to_numpy(dtype=float)
    if len(arr) < 3:
        m = float(np.nanmean(arr)) if len(arr) else np.nan
        return m, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# --------------------------------------------------------------------------- #
# Phase 1A: Cached extreme-temperature forecast audit across all PoC models
# --------------------------------------------------------------------------- #


def _compute_metrics_block(df: pd.DataFrame, site_means: pd.Series) -> dict[str, Any]:
    if df.empty:
        return {"n_rows": 0, "n_site_days": 0}
    y = df["y"].to_numpy(dtype=float)
    p = df["point"].to_numpy(dtype=float)
    smean = df["site_code"].map(site_means).to_numpy(dtype=float)
    err = p - y
    abs_err = np.abs(err)

    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    has_q = all(c in df.columns for c in q_cols)
    if has_q:
        Q = df[q_cols].to_numpy(dtype=float)
        taus = np.asarray(QUANTILES, dtype=float)[None, :]
        d = y[:, None] - Q
        pinball = np.maximum(taus * d, (taus - 1.0) * d)
        crps_row = 2.0 * pinball.mean(axis=1)
        cov80_row = ((y >= Q[:, 0]) & (y <= Q[:, -1])).astype(float)
        w80_row = Q[:, -1] - Q[:, 0]
    else:
        crps_row = abs_err
        cov80_row = np.full(len(df), np.nan)
        w80_row = np.full(len(df), np.nan)

    # Demand-weighted pooled metrics (standard PoC nMAE / nCRPS convention)
    y_sum = float(np.sum(np.abs(y)))
    nmae_pool = 100.0 * float(np.sum(abs_err)) / max(y_sum, 1e-9)
    bias_pool = 100.0 * float(np.sum(err)) / max(y_sum, 1e-9)
    ncrps_pool = 100.0 * float(np.sum(crps_row)) / max(y_sum, 1e-9)
    w80_pool = 100.0 * float(np.nansum(w80_row)) / max(y_sum, 1e-9) if has_q else np.nan

    # Equal-site-weighted metrics (prevents large hospitals dominating site-level diagnostics)
    site_df = pd.DataFrame(
        {
            "site_code": df["site_code"].to_numpy(),
            "nmae": abs_err / np.maximum(smean, 1e-9),
            "bias": err / np.maximum(smean, 1e-9),
            "ncrps": crps_row / np.maximum(smean, 1e-9),
            "cov80": cov80_row,
            "w80": w80_row / np.maximum(smean, 1e-9),
        }
    )
    by_site = site_df.groupby("site_code").mean()

    # 16:00-20:00 peak window metrics
    pk_mask = df["local_hour"].isin(PEAK_HOURS).to_numpy()
    if pk_mask.any():
        pk_y = float(np.sum(np.abs(y[pk_mask])))
        pk_nmae = 100.0 * float(np.sum(abs_err[pk_mask])) / max(pk_y, 1e-9)
        pk_bias = 100.0 * float(np.sum(err[pk_mask])) / max(pk_y, 1e-9)
        pk_cov80 = 100.0 * float(np.nanmean(cov80_row[pk_mask])) if has_q else np.nan
    else:
        pk_nmae, pk_bias, pk_cov80 = np.nan, np.nan, np.nan

    n_sd = int(df[["site_code", "local_date"]].drop_duplicates().shape[0])
    return {
        "n_rows": int(len(df)),
        "n_site_days": n_sd,
        "n_sites": int(by_site.shape[0]),
        "nmae_pct": round(nmae_pool, 3),
        "bias_pct": round(bias_pool, 3),
        "ncrps_pct": round(ncrps_pool, 3),
        "cov80_pct": round(100.0 * float(np.nanmean(cov80_row)), 2) if has_q else np.nan,
        "width80_pct": round(w80_pool, 3) if has_q else np.nan,
        "site_mean_nmae_pct": round(100.0 * float(by_site["nmae"].mean()), 3),
        "site_median_nmae_pct": round(100.0 * float(by_site["nmae"].median()), 3),
        "site_mean_bias_pct": round(100.0 * float(by_site["bias"].mean()), 3),
        "peak16_20_nmae_pct": round(pk_nmae, 3),
        "peak16_20_bias_pct": round(pk_bias, 3),
        "peak16_20_cov80_pct": round(pk_cov80, 2) if np.isfinite(pk_cov80) else np.nan,
    }


def run_phase_1a(panel: poc.Panel, meta: pd.DataFrame) -> dict[str, Any]:
    _log("=== Phase 1A: Full cached extreme-temperature forecast audit ===")
    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("y")
        .rename_axis(["target", "site_code"])
        .reset_index()
    )
    y_long = y_long.dropna(subset=["y"])
    site_means = meta["mean_kw"]

    # Daily weather + official Met Office heatwaves & UKHSA cold spells
    wd = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet",
        columns=["site_code", "date", "t_mean", "t_max", "t_min", "solar_kwh_m2"],
    )
    wd = wd[wd["site_code"].isin(panel.sites)].copy()
    wd["local_date"] = pd.to_datetime(wd["date"]).dt.normalize()

    esd = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv")
    esd["local_date"] = pd.to_datetime(esd["date"]).dt.normalize()
    ev_flags = (
        esd[["site_code", "local_date", "type", "event_id"]]
        .drop_duplicates(["site_code", "local_date"])
        .rename(columns={"type": "event_type"})
    )
    wd = wd.merge(ev_flags, on=["site_code", "local_date"], how="left")

    # Also mark national heatwave / cold-spell dates from events.csv so every PoC site on those dates is tagged
    ev = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "events.csv")
    ev_all = ev[ev["group"] == "all sites"][["event_id", "type", "start", "end"]].drop_duplicates()
    nat_hw_dates: set[pd.Timestamp] = set()
    nat_cs_dates: set[pd.Timestamp] = set()
    for _, row in ev_all.iterrows():
        rng_d = pd.date_range(row["start"], row["end"], freq="D")
        if row["type"] == "heatwave":
            nat_hw_dates.update(rng_d)
        else:
            nat_cs_dates.update(rng_d)

    wd["is_nat_heatwave"] = wd["local_date"].isin(nat_hw_dates)
    wd["is_nat_coldspell"] = wd["local_date"].isin(nat_cs_dates)
    wd = wd.drop(columns=["date"])

    # Precompute target timestamp -> local_date and local_hour lookup
    ts_df = pd.DataFrame(
        {
            "target": panel.index,
            "local_date": pd.to_datetime(panel.local_date),
            "local_hour": panel.local.hour.to_numpy(),
        }
    )

    regime_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []

    available_models = [m for m in AUDIT_MODELS if (POC_DIR / f"forecasts_{m}.parquet").exists()]
    _log(f"Found {len(available_models)} cached PoC models to score across temperature regimes.")

    for m in available_models:
        fp = POC_DIR / f"forecasts_{m}.parquet"
        f = pd.read_parquet(fp)
        f = f[f["site_code"].isin(panel.sites)].copy()
        f = f.merge(y_long, on=["target", "site_code"], how="inner")
        f = f.merge(ts_df, on="target", how="left")
        f = f.merge(wd, on=["site_code", "local_date"], how="left")
        f["site_group"] = f["site_code"].map(meta["site_group"])
        f["response_class"] = f["site_code"].map(meta["response_class"])

        regimes = {
            "all_days": np.ones(len(f), dtype=bool),
            "tmean_le_0": f["t_mean"] <= 0.0,
            "tmean_0_2": (f["t_mean"] > 0.0) & (f["t_mean"] <= 2.0),
            "tmean_le_2": f["t_mean"] <= 2.0,
            "tmean_2_6": (f["t_mean"] > 2.0) & (f["t_mean"] <= 6.0),
            "neutral_14_16": (f["t_mean"] >= 14.0) & (f["t_mean"] < 16.0),
            "tmax_25_28": (f["t_max"] >= 25.0) & (f["t_max"] < 28.0),
            "tmax_28_30": (f["t_max"] >= 28.0) & (f["t_max"] < 30.0),
            "tmax_ge_28": f["t_max"] >= 28.0,
            "tmax_ge_30": f["t_max"] >= 30.0,
            "met_heatwave": f["is_nat_heatwave"].fillna(False),
            "site_heatwave": f["event_type"] == "heatwave",
            "ukhsa_coldspell": f["is_nat_coldspell"].fillna(False),
            "site_coldspell": f["event_type"] == "cold spell",
        }
        for rname, rmask in regimes.items():
            sub = f.loc[rmask]
            rec = {"model": m, "regime": rname, **_compute_metrics_block(sub, site_means)}
            regime_rows.append(rec)

        # Group breakdowns for key regimes
        for rname in (
            "all_days",
            "tmean_le_2",
            "neutral_14_16",
            "tmax_ge_28",
            "met_heatwave",
            "ukhsa_coldspell",
        ):
            sub_r = f.loc[regimes[rname]]
            for col in ("site_group", "response_class"):
                for gval, gdf in sub_r.groupby(col, observed=True):
                    group_rows.append(
                        {
                            "model": m,
                            "regime": rname,
                            "strat_col": col,
                            "group": str(gval),
                            **_compute_metrics_block(gdf, site_means),
                        }
                    )

    audit_df = pd.DataFrame(regime_rows)
    group_df = pd.DataFrame(group_rows)
    audit_df.to_csv(OUT_DIR / "extreme_audit.csv", index=False)
    group_df.to_csv(OUT_DIR / "extreme_by_site_group.csv", index=False)

    # Headline summary for key models
    key_models = [
        "seasonal_naive",
        "lightgbm_ifs",
        "lightgbm_ifs_heat",
        "chronos2",
        "chronos2_ifs",
        "t0gamma",
        "t0gamma_ifs",
        "timestral",
        "timestral_ifs",
        "timesfm3_ifs",
        "tabpfn_ts_ifs",
        "tirex2_ifs",
    ]
    hl = audit_df[
        audit_df["model"].isin(key_models)
        & audit_df["regime"].isin(
            [
                "all_days",
                "tmean_le_2",
                "neutral_14_16",
                "tmax_ge_28",
                "met_heatwave",
                "ukhsa_coldspell",
            ]
        )
    ]
    _log("Phase 1A complete. Key nMAE / bias / cov80 snapshot on met_heatwave & tmean_le_2:")
    for reg in ("tmean_le_2", "met_heatwave", "tmax_ge_28"):
        sub = hl[hl["regime"] == reg].sort_values("nmae_pct")
        _log(f"  [{reg}] top 5 by nMAE:")
        for _, r in sub.head(5).iterrows():
            _log(
                f"    {r['model']:20s}: nMAE={r['nmae_pct']:.2f}%  bias={r['bias_pct']:+.2f}%  "
                f"pk16_20_bias={r['peak16_20_bias_pct']:+.2f}%  cov80={r['cov80_pct']:.1f}%"
            )
    return {
        "n_models_audited": len(available_models),
        "headline_regimes": hl.to_dict(orient="records"),
    }


# --------------------------------------------------------------------------- #
# Helper: Select balanced neutral weekday origins (Phase 1B) & extreme origins (Phase 1C)
# --------------------------------------------------------------------------- #


def select_neutral_origins(
    panel: poc.Panel, config: dict[str, Any], n_origins: int = 6
) -> list[poc.Origin]:
    """Select 6 balanced non-holiday neutral weekdays across the PoC test window (13-16.5 C median)."""
    wd = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "t_mean"]
    )
    wd = wd[wd["site_code"].isin(panel.sites)]
    day_t = wd.groupby("date")["t_mean"].median()
    hol = _holiday_set(range(2024, 2027))

    all_o = poc.make_origins(panel, config, config["test_start"], config["test_end"], stride_days=1)
    candidates: list[tuple[poc.Origin, float, int]] = []
    for o in all_o:
        d = pd.Timestamp(o.target_day)
        if d.dayofweek >= 5 or o.target_day in hol:
            continue
        if (d.month == 12 and d.day >= 22) or (d.month == 1 and d.day <= 3):
            continue
        if d not in day_t.index:
            continue
        tm = float(day_t.loc[d])
        if 12.0 <= tm <= 17.0:
            candidates.append((o, tm, d.month))

    # Pick spread-out months across the year closest to 15.0 C
    by_month: dict[int, list[tuple[poc.Origin, float]]] = {}
    for o, tm, m in candidates:
        by_month.setdefault(m, []).append((o, tm))
    chosen: list[poc.Origin] = []
    # Preferred seasonal spacing covering summer/autumn/spring/mild shoulder
    avail_months = sorted(by_month.keys())
    if len(avail_months) >= n_origins:
        pick_idx = np.linspace(0, len(avail_months) - 1, n_origins).round().astype(int)
        pick_months = [avail_months[i] for i in pick_idx]
        for m in pick_months:
            best = min(by_month[m], key=lambda item: abs(item[1] - 15.0))[0]
            chosen.append(best)
    else:
        candidates.sort(key=lambda item: abs(item[1] - 15.0))
        chosen = [c[0] for c in candidates[:n_origins]]

    chosen.sort(key=lambda o: o.target_day)
    _log(
        "Selected %d neutral weekday origins: %s"  # noqa: UP031
        % (
            len(chosen),
            ", ".join(
                f"{pd.Timestamp(o.target_day):%Y-%m-%d} ({day_t.loc[pd.Timestamp(o.target_day)]:.1f}C)"
                for o in chosen
            ),
        )
    )
    return chosen


def select_extreme_event_origins(
    panel: poc.Panel, config: dict[str, Any]
) -> tuple[list[poc.Origin], pd.DataFrame]:
    """Select 18 core extreme days covering all 4 Met Office heatwaves (12d) & both UKHSA cold spells (6d)."""
    ev = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "events.csv")
    ev = ev[ev["group"] == "all sites"].copy()
    ev["start_ts"] = pd.to_datetime(ev["start"])
    ev["end_ts"] = pd.to_datetime(ev["end"])
    t_start = pd.Timestamp(config["test_start"])
    t_end = pd.Timestamp(config["test_end"])
    ev_test = ev[(ev["end_ts"] >= t_start) & (ev["start_ts"] <= t_end)].sort_values("start_ts")

    wd = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "t_mean", "t_max"]
    )
    wd = wd[wd["site_code"].isin(panel.sites)]
    day_agg = wd.groupby("date")[["t_mean", "t_max"]].median()

    selected_days: list[dict[str, Any]] = []
    for _, row in ev_test.iterrows():
        days = pd.date_range(max(row["start_ts"], t_start), min(row["end_ts"], t_end), freq="D")
        sub = day_agg.reindex(days).dropna()
        if sub.empty:
            continue
        k = min(3, len(sub))
        if row["type"] == "heatwave":
            picked = sub.sort_values("t_max", ascending=False).head(k).index.sort_values()
        else:
            picked = sub.sort_values("t_mean", ascending=True).head(k).index.sort_values()
        for d in picked:
            selected_days.append(
                {
                    "date": d,
                    "event_id": row["event_id"],
                    "event_type": row["type"],
                    "uk_t_mean": float(sub.loc[d, "t_mean"]),
                    "uk_t_max": float(sub.loc[d, "t_max"]),
                }
            )

    ev_days_df = (
        pd.DataFrame(selected_days)
        .drop_duplicates("date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    all_o = {
        pd.Timestamp(o.target_day): o
        for o in poc.make_origins(
            panel, config, config["test_start"], config["test_end"], stride_days=1
        )
    }
    origins = [all_o[d] for d in ev_days_df["date"] if d in all_o]
    ev_days_df = ev_days_df[ev_days_df["date"].isin(all_o)].reset_index(drop=True)
    _log(
        f"Selected {len(origins)} core extreme event origins "
        f"({int((ev_days_df['event_type'] == 'heatwave').sum())} heatwave days, "
        f"{int((ev_days_df['event_type'] == 'cold spell').sum())} cold-spell days)."
    )
    return origins, ev_days_df


# --------------------------------------------------------------------------- #
# Helper: Build covariate windows (including counterfactual shifts & ssrd)
# --------------------------------------------------------------------------- #


def _build_windows_for_variant(
    cw_era5: fmc.CovariateWindows,
    cw_ifs: fmc.CovariateWindows,
    panel: poc.Panel,
    keys: list[tuple[poc.Origin, str]],
    L: int,
    H: int,
    mode: str,
    delta_t: float = 0.0,
    include_ssrd: bool = False,
) -> tuple[list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]], list[str]]:
    """Build raw (unstandardised) past/future covariate dicts for Chronos-2 & standardised arrays for external models."""
    site_index = {s: j for j, s in enumerate(panel.sites)}
    T = len(panel.index)
    era5_ssrd = cw_era5.cov.era5["ssrd"] if include_ssrd else None
    names = list(cw_era5.names) + (["ssrd"] if include_ssrd else [])
    windows = []
    for o, s in keys:
        j = site_index[s]
        if mode == "ifs":
            past, future = cw_ifs.window(o, j, s, L, H)
        else:
            past, future = cw_era5.window(o, j, s, L, H)
        if include_ssrd and era5_ssrd is not None:
            ctx = np.clip(np.arange(o.origin_pos - L + 1, o.origin_pos + 1), 0, T - 1)
            fut = np.clip(np.arange(o.origin_pos + 1, o.origin_pos + 1 + H), 0, T - 1)
            past["ssrd"] = fmc.clean(era5_ssrd[ctx, j])
            future["ssrd"] = fmc.clean(era5_ssrd[fut, j])

        if mode == "delta_t":
            t_new = future["t2m"] + np.float32(delta_t)
            # Preserve approximate relative humidity (constant dewpoint depression) without supersaturation
            d_new = np.minimum(future["d2m"] + np.float32(delta_t), t_new)
            future["t2m"] = t_new.astype("float32")
            future["d2m"] = d_new.astype("float32")
        elif mode == "neutral_15c":
            # Shift future target-day temperature so its target-day mean equals 15.0 C
            steps = o.target_pos - o.origin_pos - 1
            cur_mean = float(np.mean(future["t2m"][steps]))
            shift = np.float32(15.0 - cur_mean)
            t_new = future["t2m"] + shift
            d_new = np.minimum(future["d2m"] + shift, t_new)
            future["t2m"] = t_new.astype("float32")
            future["d2m"] = d_new.astype("float32")

        windows.append((past, future))
    return windows, names


def _windows_to_std_array(
    windows: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]], names: list[str]
) -> np.ndarray:
    arrs = []
    for past, future in windows:
        ps, fs = fmc.standardise(past, future)
        arrs.append(np.stack([np.concatenate([ps[n], fs[n]]) for n in names]))
    return np.stack(arrs).astype("float32")


def _run_chronos2_on_windows(
    pipe,
    X: np.ndarray,
    windows: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    horizon: int,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    qs, pts = [], []
    chunk = 512
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(X), chunk):
            end = min(start + chunk, len(X))
            inputs = [
                {"target": X[i], "past_covariates": past, "future_covariates": future}
                for i, (past, future) in enumerate(windows[start:end], start=start)
            ]
            q, mean = pipe.predict_quantiles(
                inputs,
                prediction_length=horizon,
                quantile_levels=QUANTILES,
                batch_size=batch_size,
            )
            qs.append(_to_array(q, torch))
            pts.append(_to_array(mean, torch))
    return np.concatenate(qs, axis=0).astype("float32"), np.concatenate(pts, axis=0).astype(
        "float32"
    )


def _run_external_manifest(
    config: dict[str, Any], model_name: str, jobs: list[dict[str, Any]]
) -> None:
    spec = config["external_models"][model_name]
    manifest_path = CACHE_DIR / f"manifest_{model_name}.json"
    manifest_path.write_text(json.dumps(jobs, indent=2))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env.setdefault("HF_HUB_OFFLINE", "1")
    prepend = [str(Path(interpreter(spec)).parent), *spec.get("path_prepend", [])]
    env["PATH"] = os.pathsep.join([*prepend, env.get("PATH", "")])
    env.update({k: str(v) for k, v in spec.get("env", {}).items()})
    cmd = [
        interpreter(spec),
        str(WORKER),
        "--model",
        model_name,
        "--manifest",
        str(manifest_path),
        "--batch-size",
        "32",
    ]
    _log(f"Launching external GPU 1 worker for {model_name} ({len(jobs)} jobs)...")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"External worker failed for {model_name} (exit {proc.returncode})")
    _log(f"Finished external worker {model_name} in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------- #
# Helper: LightGBM trained counterfactual & extreme comparator
# --------------------------------------------------------------------------- #


def _train_lgbm_variant(
    panel: poc.Panel, config: dict[str, Any], cov: Covariates, hol: set, variant: str
) -> tuple[dict[float, Any], list[str]]:
    params = {**config["lightgbm"], "n_jobs": 16}
    weather = gbm.VARIANT_WEATHER[variant]
    heat = variant in gbm.VARIANT_HEAT
    fit_quantiles = [0.1, 0.5, 0.9]
    train_origins = poc.make_origins(
        panel,
        config,
        config["train_start"],
        config["train_end"],
        int(params.get("train_origin_stride_days", 1)),
    )
    train = build_rows(panel, train_origins, cov, weather, hol, heat=heat).dropna(subset=["y"])
    cutoff = train["origin"].max() - pd.Timedelta(days=int(params.get("valid_last_days", 60)))
    fit, val = train[train["origin"] <= cutoff], train[train["origin"] > cutoff]
    features = [c for c in train.columns if c not in gbm.NON_FEATURES]
    models = {}
    for a in fit_quantiles:
        models[a] = gbm._fit_quantile(
            fit[features], fit["y"].to_numpy(), val[features], val["y"].to_numpy(), a, params
        )
    return models, features


def _predict_lgbm_perturbed(
    models: dict[float, Any],
    features: list[str],
    base_df: pd.DataFrame,
    delta_t: float | None = None,
    neutral_15c: bool = False,
    heat: bool = False,
) -> pd.DataFrame:
    df = base_df.copy()
    if neutral_15c:
        # Shift each (origin, site) target day so its mean forecast temperature equals 15.0 C
        day_mean = df.groupby(["origin", "site_code"], observed=True)["f_t2m_mean"].transform(
            "mean"
        )
        shift = (15.0 - day_mean).astype("float32")
    elif delta_t is not None and delta_t != 0.0:
        shift = np.float32(delta_t)
    else:
        shift = np.float32(0.0)

    for c in ("f_t2m_ctrl", "f_t2m_mean", "f_t2m_daymean", "t2m"):
        if c in df.columns:
            df[c] = (df[c] + shift).astype("float32")
    if "f_d2m_mean" in df.columns and "f_t2m_mean" in df.columns:
        df["f_d2m_mean"] = np.minimum(df["f_d2m_mean"] + shift, df["f_t2m_mean"]).astype("float32")
    if "d2m" in df.columns and "t2m" in df.columns:
        df["d2m"] = np.minimum(df["d2m"] + shift, df["t2m"]).astype("float32")

    if heat and "f_t2m_daymax" in df.columns:
        bias = station_bias().reindex(df["site_code"]).fillna(0.0).to_numpy(dtype="float32")
        for c in ("f_t2m_daymax", "f_t2m_daymin", "f_t2m_eve"):
            if c in df.columns:
                df[c] = (df[c] + shift).astype("float32")
        tmax_bc = df["f_t2m_daymax"].to_numpy(dtype="float32") + bias
        tmean = df["f_t2m_daymean"].to_numpy(dtype="float32")
        df["f_t2m_daymax_bc"] = tmax_bc
        df["f_cdd20"] = np.maximum(tmean - 20.0, 0.0).astype("float32")
        df["f_hdd14"] = np.maximum(14.0 - tmean, 0.0).astype("float32")
        df["f_hot25"] = (tmax_bc >= 25.0).astype("float32")
        df["f_hot28"] = (tmax_bc >= 28.0).astype("float32")

    scale = df["scale"].to_numpy(dtype=float)
    q10 = models[0.1].predict(df[features]) * scale
    q50 = models[0.5].predict(df[features]) * scale
    q90 = models[0.9].predict(df[features]) * scale
    arr = np.sort(np.stack([q10, q50, q90], axis=1), axis=1)
    out = df[["site_code", "origin", "target"]].copy()
    out["q10"] = arr[:, 0]
    out["q50"] = arr[:, 1]
    out["q90"] = arr[:, 2]
    out["point"] = arr[:, 1]
    return out


# --------------------------------------------------------------------------- #
# Helper: Extract target-day steps from (N, H, Q) arrays into long DataFrame
# --------------------------------------------------------------------------- #


def _extract_target_rows(
    model_label: str,
    keys: list[tuple[poc.Origin, str]],
    Q: np.ndarray,
    panel: poc.Panel,
    tag_col: str,
    tag_vals: list[Any],
    P: np.ndarray | None = None,
) -> pd.DataFrame:
    """Q: (N, H, 9) over QUANTILES; picks target_pos for each origin."""
    q10_i = QUANTILES.index(0.1)
    q50_i = QUANTILES.index(0.5)
    q90_i = QUANTILES.index(0.9)
    frames = []
    for i, (o, s) in enumerate(keys):
        steps = o.target_pos - o.origin_pos - 1
        qi = np.sort(Q[i, steps, :], axis=1)
        pt = P[i, steps] if P is not None else qi[:, q50_i]
        d = {
            "model": model_label,
            tag_col: tag_vals[i],
            "site_code": s,
            "origin": o.origin_time,
            "target": panel.index[o.target_pos],
            "local_date": pd.to_datetime(panel.local_date[o.target_pos]),
            "local_hour": panel.local[o.target_pos].hour.to_numpy(),
            "point": pt.astype("float32"),
            "q10": qi[:, q10_i].astype("float32"),
            "q50": qi[:, q50_i].astype("float32"),
            "q90": qi[:, q90_i].astype("float32"),
        }
        for k_idx, ql in enumerate(QUANTILES):
            d[f"q{int(ql * 100):02d}"] = qi[:, k_idx].astype("float32")
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Phase 1B + 1C Runner (GPU 1 for Chronos-2, Timestral, T0-gamma + LightGBM)
# --------------------------------------------------------------------------- #


def run_phase_1b_and_1c(
    panel: poc.Panel, config: dict[str, Any], meta: pd.DataFrame
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    L = int(config["context_periods"])
    cw_era5 = fmc.CovariateWindows(config, panel, "era5")
    cw_ifs = fmc.CovariateWindows(config, panel, "ifs")
    hol = _holiday_set(range(2020, 2028))

    # --- Build Phase 1B inputs: 6 neutral origins x 91 sites x 9 delta_t ---
    neutral_origins = select_neutral_origins(panel, config, n_origins=6)
    base_keys_1b, base_X_1b, H_1b = contexts_for(panel, neutral_origins, config)
    _log(
        f"Phase 1B grid: {len(neutral_origins)} origins x {len(panel.sites)} sites x "
        f"{len(DELTA_TEMPS)} dT = {len(base_keys_1b) * len(DELTA_TEMPS):,} contexts (H={H_1b})"
    )

    all_keys_1b: list[tuple[poc.Origin, str]] = []
    all_dt_1b: list[float] = []
    all_X_1b_list: list[np.ndarray] = []
    all_win_1b: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
    names_14: list[str] = []
    for dt in DELTA_TEMPS:
        wins, names_14 = _build_windows_for_variant(
            cw_era5,
            cw_ifs,
            panel,
            base_keys_1b,
            L,
            H_1b,
            mode="delta_t",
            delta_t=dt,
            include_ssrd=False,
        )
        all_keys_1b.extend(base_keys_1b)
        all_dt_1b.extend([dt] * len(base_keys_1b))
        all_X_1b_list.append(base_X_1b)
        all_win_1b.extend(wins)
    X_1b = np.concatenate(all_X_1b_list, axis=0)

    # --- Build Phase 1C inputs: 18 core extreme event origins x 91 sites x 4 variants ---
    ev_origins, ev_days_df = select_extreme_event_origins(panel, config)
    base_keys_1c, base_X_1c, H_1c = contexts_for(panel, ev_origins, config)
    _log(
        f"Phase 1C grid: {len(ev_origins)} event days x {len(panel.sites)} sites = "
        f"{len(base_keys_1c):,} site-days per variant (H={H_1c})"
    )

    win_1c_ifs, _ = _build_windows_for_variant(
        cw_era5, cw_ifs, panel, base_keys_1c, L, H_1c, mode="ifs", include_ssrd=False
    )
    win_1c_era5, _ = _build_windows_for_variant(
        cw_era5, cw_ifs, panel, base_keys_1c, L, H_1c, mode="era5", include_ssrd=False
    )
    win_1c_neutral, _ = _build_windows_for_variant(
        cw_era5, cw_ifs, panel, base_keys_1c, L, H_1c, mode="neutral_15c", include_ssrd=False
    )
    win_1c_ssrd, names_15 = _build_windows_for_variant(
        cw_era5, cw_ifs, panel, base_keys_1c, L, H_1c, mode="era5", include_ssrd=True
    )

    # Save shared external worker .npz inputs (standardised) once
    ext_in_1b = CACHE_DIR / "ext_input_1b_sweep.npz"
    ext_in_1c_14 = CACHE_DIR / "ext_input_1c_base3.npz"
    ext_in_1c_15 = CACHE_DIR / "ext_input_1c_ssrd.npz"

    if not ext_in_1b.exists():
        _log("Preparing standardised covariate tensors for external TSFM workers...")
        cov_1b = _windows_to_std_array(all_win_1b, names_14)
        np.savez(
            ext_in_1b,
            contexts=X_1b.astype("float32"),
            horizon=np.int64(H_1b),
            quantiles=np.asarray(QUANTILES, dtype="float32"),
            covariates=cov_1b,
        )
        del cov_1b

    if not ext_in_1c_14.exists():
        cov_1c_14 = np.concatenate(
            [
                _windows_to_std_array(win_1c_ifs, names_14),
                _windows_to_std_array(win_1c_era5, names_14),
                _windows_to_std_array(win_1c_neutral, names_14),
            ],
            axis=0,
        )
        X_1c_3 = np.concatenate([base_X_1c, base_X_1c, base_X_1c], axis=0)
        np.savez(
            ext_in_1c_14,
            contexts=X_1c_3.astype("float32"),
            horizon=np.int64(H_1c),
            quantiles=np.asarray(QUANTILES, dtype="float32"),
            covariates=cov_1c_14,
        )
        del cov_1c_14, X_1c_3

    if not ext_in_1c_15.exists():
        cov_1c_15 = _windows_to_std_array(win_1c_ssrd, names_15)
        np.savez(
            ext_in_1c_15,
            contexts=base_X_1c.astype("float32"),
            horizon=np.int64(H_1c),
            quantiles=np.asarray(QUANTILES, dtype="float32"),
            covariates=cov_1c_15,
        )
        del cov_1c_15

    # ------------------------------------------------------------------ #
    # 1. Run Chronos-2 on GPU 1 (both Phase 1B and Phase 1C)
    # ------------------------------------------------------------------ #
    c2_1b_path = CACHE_DIR / "chronos2_1b.parquet"
    c2_1c_path = CACHE_DIR / "chronos2_1c.parquet"
    if not (c2_1b_path.exists() and c2_1c_path.exists()):
        import torch

        from sense_energy.models.foundation import load_chronos2

        _log("Loading Chronos-2 on GPU 1 (CUDA_VISIBLE_DEVICES=1 -> cuda:0)...")
        pipe = load_chronos2("cuda:0")
        t0 = time.time()
        if not c2_1b_path.exists():
            Q_1b, P_1b = _run_chronos2_on_windows(pipe, X_1b, all_win_1b, H_1b, batch_size=256)
            df_c2_1b = _extract_target_rows(
                "chronos2", all_keys_1b, Q_1b, panel, "delta_t", all_dt_1b, P_1b
            )
            df_c2_1b.to_parquet(c2_1b_path, index=False)
            _log(f"Chronos-2 Phase 1B finished in {time.time() - t0:.1f}s ({len(df_c2_1b):,} rows)")
        if not c2_1c_path.exists():
            t1 = time.time()
            parts = []
            for vname, wins in (
                ("ifs", win_1c_ifs),
                ("era5", win_1c_era5),
                ("neutral_15c", win_1c_neutral),
                ("era5_ssrd", win_1c_ssrd),
            ):
                Qv, Pv = _run_chronos2_on_windows(pipe, base_X_1c, wins, H_1c, batch_size=256)
                parts.append(
                    _extract_target_rows(
                        "chronos2",
                        base_keys_1c,
                        Qv,
                        panel,
                        "variant",
                        [vname] * len(base_keys_1c),
                        Pv,
                    )
                )
            df_c2_1c = pd.concat(parts, ignore_index=True)
            df_c2_1c.to_parquet(c2_1c_path, index=False)
            _log(f"Chronos-2 Phase 1C finished in {time.time() - t1:.1f}s ({len(df_c2_1c):,} rows)")
        del pipe
        torch.cuda.empty_cache()
    else:
        _log("Loaded cached Chronos-2 Phase 1B & 1C outputs.")

    # ------------------------------------------------------------------ #
    # 2. Run Timestral-209M and T0-gamma on GPU 1 via external batch worker
    # ------------------------------------------------------------------ #
    for ext_model in ("timestral", "t0gamma"):
        out_1b_npz = CACHE_DIR / f"{ext_model}_1b_out.npz"
        out_1c_base_npz = CACHE_DIR / f"{ext_model}_1c_base3_out.npz"
        out_1c_ssrd_npz = CACHE_DIR / f"{ext_model}_1c_ssrd_out.npz"
        jobs = [
            {"label": f"{ext_model}_1b_sweep", "input": str(ext_in_1b), "output": str(out_1b_npz)},
            {
                "label": f"{ext_model}_1c_base3",
                "input": str(ext_in_1c_14),
                "output": str(out_1c_base_npz),
            },
            {
                "label": f"{ext_model}_1c_ssrd",
                "input": str(ext_in_1c_15),
                "output": str(out_1c_ssrd_npz),
            },
        ]
        if not all(Path(j["output"]).exists() for j in jobs):
            _run_external_manifest(config, ext_model, jobs)

        pq_1b = CACHE_DIR / f"{ext_model}_1b.parquet"
        if not pq_1b.exists():
            res = np.load(out_1b_npz)
            Q = to_grid(res["quantiles"].astype("float64"), res["levels"], QUANTILES).astype(
                "float32"
            )
            df_m = _extract_target_rows(ext_model, all_keys_1b, Q, panel, "delta_t", all_dt_1b)
            df_m.to_parquet(pq_1b, index=False)

        pq_1c = CACHE_DIR / f"{ext_model}_1c.parquet"
        if not pq_1c.exists():
            res_b = np.load(out_1c_base_npz)
            Qb = to_grid(res_b["quantiles"].astype("float64"), res_b["levels"], QUANTILES).astype(
                "float32"
            )
            n0 = len(base_keys_1c)
            res_s = np.load(out_1c_ssrd_npz)
            Qs = to_grid(res_s["quantiles"].astype("float64"), res_s["levels"], QUANTILES).astype(
                "float32"
            )
            parts = [
                _extract_target_rows(
                    ext_model, base_keys_1c, Qb[0:n0], panel, "variant", ["ifs"] * n0
                ),
                _extract_target_rows(
                    ext_model, base_keys_1c, Qb[n0 : 2 * n0], panel, "variant", ["era5"] * n0
                ),
                _extract_target_rows(
                    ext_model,
                    base_keys_1c,
                    Qb[2 * n0 : 3 * n0],
                    panel,
                    "variant",
                    ["neutral_15c"] * n0,
                ),
                _extract_target_rows(
                    ext_model, base_keys_1c, Qs, panel, "variant", ["era5_ssrd"] * n0
                ),
            ]
            pd.concat(parts, ignore_index=True).to_parquet(pq_1c, index=False)

    # ------------------------------------------------------------------ #
    # 3. Train & probe LightGBM + IFS and LightGBM + IFS Heat
    # ------------------------------------------------------------------ #
    lgb_1b_path = CACHE_DIR / "lightgbm_1b.parquet"
    lgb_1c_path = CACHE_DIR / "lightgbm_1c.parquet"
    if not (lgb_1b_path.exists() and lgb_1c_path.exists()):
        _log(
            "Training LightGBM + IFS and LightGBM + IFS Heat comparators for counterfactual probing..."
        )
        ts_lookup = pd.DataFrame(
            {
                "target": panel.index,
                "local_date": pd.to_datetime(panel.local_date),
                "local_hour": panel.local.hour.to_numpy(),
            }
        )
        parts_1b, parts_1c = [], []
        for variant in ("lightgbm_ifs", "lightgbm_ifs_heat"):
            is_heat = variant == "lightgbm_ifs_heat"
            models, feat_cols = _train_lgbm_variant(panel, config, cw_ifs.cov, hol, variant)
            # Phase 1B: build IFS rows for neutral origins (fallback to ERA5 if any IFS missing)
            base_1b_df = build_rows(
                panel, neutral_origins, cw_ifs.cov, "ifs", hol, with_target=False, heat=is_heat
            )
            for dt in DELTA_TEMPS:
                p_df = _predict_lgbm_perturbed(
                    models, feat_cols, base_1b_df, delta_t=dt, heat=is_heat
                )
                p_df["model"] = variant
                p_df["delta_t"] = dt
                p_df = p_df.merge(ts_lookup, on="target", how="left")
                parts_1b.append(p_df)
            # Phase 1C: real IFS and counterfactual neutral_15c on the 18 extreme event days
            base_1c_df = build_rows(
                panel, ev_origins, cw_ifs.cov, "ifs", hol, with_target=False, heat=is_heat
            )
            for vname, neu in (("ifs", False), ("neutral_15c", True)):
                p_df = _predict_lgbm_perturbed(
                    models, feat_cols, base_1c_df, neutral_15c=neu, heat=is_heat
                )
                p_df["model"] = variant
                p_df["variant"] = vname
                p_df = p_df.merge(ts_lookup, on="target", how="left")
                parts_1c.append(p_df)
        pd.concat(parts_1b, ignore_index=True).to_parquet(lgb_1b_path, index=False)
        pd.concat(parts_1c, ignore_index=True).to_parquet(lgb_1c_path, index=False)
        _log("LightGBM counterfactual probing complete.")

    # ------------------------------------------------------------------ #
    # 4. Aggregate Phase 1B: Curves, 24h Diurnal Profiles, Site Slopes
    # ------------------------------------------------------------------ #
    _log("Aggregating Phase 1B counterfactual curves, diurnal profiles & site slopes...")
    df_1b = pd.concat(
        [
            pd.read_parquet(CACHE_DIR / "chronos2_1b.parquet"),
            pd.read_parquet(CACHE_DIR / "timestral_1b.parquet"),
            pd.read_parquet(CACHE_DIR / "t0gamma_1b.parquet"),
            pd.read_parquet(CACHE_DIR / "lightgbm_1b.parquet"),
        ],
        ignore_index=True,
    )
    df_1b["site_group"] = df_1b["site_code"].map(meta["site_group"])
    df_1b["response_class"] = df_1b["site_code"].map(meta["response_class"])
    df_1b["width80"] = df_1b["q90"] - df_1b["q10"]

    # Attach baseline temperature for each (site, local_date) so we know implied absolute T_mean
    wd_day = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "t_mean"]
    )
    wd_day["local_date"] = pd.to_datetime(wd_day["date"]).dt.normalize()
    df_1b = df_1b.merge(
        wd_day[["site_code", "local_date", "t_mean"]], on=["site_code", "local_date"], how="left"
    )
    df_1b["t_implied"] = df_1b["t_mean"] + df_1b["delta_t"]

    # Daily mean, daily peak, 16-20 peak, and interval width per (model, site, origin, delta_t)
    day_1b = (
        df_1b.groupby(
            ["model", "site_code", "site_group", "response_class", "origin", "delta_t"],
            observed=True,
        )
        .agg(
            daily_mean=("point", "mean"),
            daily_peak=("point", "max"),
            width80_mean=("width80", "mean"),
            t_implied=("t_implied", "mean"),
        )
        .reset_index()
    )
    pk_1b = (
        df_1b[df_1b["local_hour"].isin(PEAK_HOURS)]
        .groupby(["model", "site_code", "origin", "delta_t"], observed=True)["point"]
        .mean()
        .rename("peak16_20_mean")
        .reset_index()
    )
    day_1b = day_1b.merge(pk_1b, on=["model", "site_code", "origin", "delta_t"], how="left")

    base0 = day_1b[day_1b["delta_t"] == 0.0][
        [
            "model",
            "site_code",
            "origin",
            "daily_mean",
            "daily_peak",
            "peak16_20_mean",
            "width80_mean",
        ]
    ].rename(
        columns={
            "daily_mean": "base_mean",
            "daily_peak": "base_peak",
            "peak16_20_mean": "base_pk16_20",
            "width80_mean": "base_w80",
        }
    )
    day_1b = day_1b.merge(base0, on=["model", "site_code", "origin"], how="left")
    day_1b["pct_mean"] = 100.0 * (
        day_1b["daily_mean"] / np.maximum(day_1b["base_mean"], 1e-6) - 1.0
    )
    day_1b["pct_peak"] = 100.0 * (
        day_1b["daily_peak"] / np.maximum(day_1b["base_peak"], 1e-6) - 1.0
    )
    day_1b["pct_pk16_20"] = 100.0 * (
        day_1b["peak16_20_mean"] / np.maximum(day_1b["base_pk16_20"], 1e-6) - 1.0
    )
    day_1b["pct_width80"] = 100.0 * (
        day_1b["width80_mean"] / np.maximum(day_1b["base_w80"], 1e-6) - 1.0
    )

    # 1B-1: Nonlinear counterfactual curves by model & site group with site-cluster bootstrap 95% CIs
    curve_rows = []
    for m_name, gm in day_1b.groupby("model"):
        for g_label, g_mask in (
            ("all_sites", np.ones(len(gm), dtype=bool)),
            ("no_chp", gm["site_group"] != "on-site CHP"),
            ("inpatient", gm["site_group"] == "inpatient"),
            ("outpatient", gm["site_group"] == "outpatient"),
            ("on-site CHP", gm["site_group"] == "on-site CHP"),
            ("cooling riser", gm["response_class"] == "cooling riser"),
            ("heating-tail faller", gm["response_class"] == "heating-tail faller"),
        ):
            sub_g = gm.loc[g_mask]
            for dt, gdt in sub_g.groupby("delta_t"):
                by_site = gdt.groupby("site_code")[
                    ["pct_mean", "pct_peak", "pct_pk16_20", "pct_width80", "t_implied"]
                ].mean()
                m_mean, lo_mean, hi_mean = _site_cluster_boot_ci(by_site["pct_mean"])
                m_peak, lo_peak, hi_peak = _site_cluster_boot_ci(by_site["pct_peak"])
                m_pk16, lo_pk16, hi_pk16 = _site_cluster_boot_ci(by_site["pct_pk16_20"])
                m_w80, lo_w80, hi_w80 = _site_cluster_boot_ci(by_site["pct_width80"])
                curve_rows.append(
                    {
                        "model": m_name,
                        "group": g_label,
                        "delta_t": float(dt),
                        "t_implied_mean": round(float(by_site["t_implied"].mean()), 2),
                        "n_sites": int(len(by_site)),
                        "pct_mean": round(m_mean, 3),
                        "pct_mean_lo": round(lo_mean, 3),
                        "pct_mean_hi": round(hi_mean, 3),
                        "pct_peak": round(m_peak, 3),
                        "pct_peak_lo": round(lo_peak, 3),
                        "pct_peak_hi": round(hi_peak, 3),
                        "pct_pk16_20": round(m_pk16, 3),
                        "pct_pk16_20_lo": round(lo_pk16, 3),
                        "pct_pk16_20_hi": round(hi_pk16, 3),
                        "pct_width80": round(m_w80, 3),
                        "pct_width80_lo": round(lo_w80, 3),
                        "pct_width80_hi": round(hi_w80, 3),
                    }
                )
    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(OUT_DIR / "counterfactual_curves.csv", index=False)

    # 1B-2: 24-hour diurnal heat (+12 C) & extreme heat (+16 C) & cold (-14 C) curves
    hr_agg = (
        df_1b[df_1b["delta_t"].isin((-18.0, -14.0, 0.0, 12.0, 16.0))]
        .groupby(
            ["model", "site_code", "site_group", "origin", "local_hour", "delta_t"], observed=True
        )["point"]
        .mean()
        .reset_index()
    )
    hr_base = hr_agg[hr_agg["delta_t"] == 0.0][
        ["model", "site_code", "origin", "local_hour", "point"]
    ].rename(columns={"point": "base_pt"})
    hr_agg = hr_agg.merge(hr_base, on=["model", "site_code", "origin", "local_hour"], how="left")
    hr_agg["pct_change"] = 100.0 * (hr_agg["point"] / np.maximum(hr_agg["base_pt"], 1e-6) - 1.0)

    hr_rows = []
    for (m_name, dt, hr), g in hr_agg[hr_agg["delta_t"] != 0.0].groupby(
        ["model", "delta_t", "local_hour"]
    ):
        for g_label, g_mask in (
            ("all_sites", np.ones(len(g), dtype=bool)),
            ("no_chp", g["site_group"] != "on-site CHP"),
            ("inpatient", g["site_group"] == "inpatient"),
            ("outpatient", g["site_group"] == "outpatient"),
        ):
            sub = g.loc[g_mask]
            by_site = sub.groupby("site_code")["pct_change"].mean()
            mv, lo, hi = _site_cluster_boot_ci(by_site)
            hr_rows.append(
                {
                    "model": m_name,
                    "group": g_label,
                    "delta_t": float(dt),
                    "hour": int(hr),
                    "pct_change": round(mv, 3),
                    "lo": round(lo, 3),
                    "hi": round(hi, 3),
                }
            )
    hourly_df = pd.DataFrame(hr_rows)
    hourly_df.to_csv(OUT_DIR / "counterfactual_hourly.csv", index=False)

    # 1B-3: Site-by-site counterfactual cold & heat slopes vs causal empirical-Bayes slopes
    site_day_mean = (
        day_1b.groupby(["model", "site_code", "delta_t"])[
            ["pct_mean", "pct_pk16_20", "pct_width80"]
        ]
        .mean()
        .reset_index()
    )
    piv_mean = site_day_mean.pivot(
        index=["model", "site_code"], columns="delta_t", values="pct_mean"
    )
    piv_pk = site_day_mean.pivot(
        index=["model", "site_code"], columns="delta_t", values="pct_pk16_20"
    )

    slope_df = pd.DataFrame(index=piv_mean.index).reset_index()
    # Cold slope (%/degC below neutral using dT=-14 C and dT=-18 C average slope)
    slope_df["cf_cold_slope_pct"] = 0.5 * (
        piv_mean[-14.0].to_numpy() / 14.0 + piv_mean[-18.0].to_numpy() / 18.0
    )
    # Heat slope (%/degC above +4 C -> +16 C, matching CDD20 range ~19 C -> 31 C!)
    slope_df["cf_heat_slope_pct"] = (piv_mean[16.0].to_numpy() - piv_mean[4.0].to_numpy()) / 12.0
    slope_df["cf_heat_uplift_p12_pct"] = piv_mean[12.0].to_numpy()
    slope_df["cf_heat_uplift_p16_pct"] = piv_mean[16.0].to_numpy()
    slope_df["cf_cold_uplift_m14_pct"] = piv_mean[-14.0].to_numpy()
    slope_df["cf_pk16_20_heat_slope_pct"] = (
        piv_pk[16.0].to_numpy() - piv_pk[4.0].to_numpy()
    ) / 12.0
    slope_df["cf_pk16_20_uplift_p12_pct"] = piv_pk[12.0].to_numpy()

    slope_df = slope_df.merge(
        meta.reset_index()[
            [
                "site_code",
                "site_group",
                "response_class",
                "mean_kw",
                "fe_heat_pct",
                "fe_heat_se_pct",
                "fe_hot_afternoon_pct",
                "fe_warm_night_pct",
                "fe_cold_pct",
                "eb_heat_pct",
                "eb_cold_pct",
            ]
        ],
        on="site_code",
        how="left",
    )
    slope_df.to_csv(OUT_DIR / "counterfactual_site_slopes.csv", index=False)

    # Compute correlation & riser-vs-faller separation table per model
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    het_rows = []
    for m_name, gm in slope_df.groupby("model"):
        noc = gm[gm["site_group"] != "on-site CHP"]
        for label, cf_col, true_col in (
            ("cold_slope", "cf_cold_slope_pct", "eb_cold_pct"),
            ("heat_slope_cdd20", "cf_heat_slope_pct", "fe_heat_pct"),
            ("heat_slope_eb", "cf_heat_slope_pct", "eb_heat_pct"),
            ("hot_afternoon_pk16_20", "cf_pk16_20_heat_slope_pct", "fe_hot_afternoon_pct"),
        ):
            sub = noc[[cf_col, true_col, "response_class"]].dropna()
            r_p = float(sub[cf_col].corr(sub[true_col]))
            rho_s = float(spearmanr(sub[cf_col], sub[true_col]).statistic)
            # Calibration slope (true on cf) and amplitude ratio (mean cf / mean true)
            b_cal = (
                float(np.polyfit(sub[cf_col], sub[true_col], 1)[0])
                if sub[cf_col].std() > 1e-6
                else np.nan
            )
            amp_ratio = (
                float(sub[cf_col].mean() / sub[true_col].mean())
                if abs(sub[true_col].mean()) > 1e-6
                else np.nan
            )
            rf = sub[sub["response_class"].isin(["cooling riser", "heating-tail faller"])]
            auc_rf = (
                float(
                    roc_auc_score((rf["response_class"] == "cooling riser").astype(int), rf[cf_col])
                )
                if rf["response_class"].nunique() == 2
                else np.nan
            )
            het_rows.append(
                {
                    "model": m_name,
                    "target": label,
                    "n_sites": int(len(sub)),
                    "pearson_r": round(r_p, 3),
                    "spearman_rho": round(rho_s, 3),
                    "mean_cf_pct": round(float(sub[cf_col].mean()), 3),
                    "mean_true_pct": round(float(sub[true_col].mean()), 3),
                    "amplitude_ratio": round(amp_ratio, 3) if np.isfinite(amp_ratio) else np.nan,
                    "sd_cf_pct": round(float(sub[cf_col].std()), 3),
                    "sd_true_pct": round(float(sub[true_col].std()), 3),
                    "calibration_slope": round(b_cal, 3) if np.isfinite(b_cal) else np.nan,
                    "riser_vs_faller_auc": round(auc_rf, 3) if np.isfinite(auc_rf) else np.nan,
                }
            )
    het_df = pd.DataFrame(het_rows)
    het_df.to_csv(OUT_DIR / "counterfactual_heterogeneity_alignment.csv", index=False)

    # ------------------------------------------------------------------ #
    # 5. Aggregate Phase 1C: Real Extreme Events + SSRD Ablation + Battery Peak Capture
    # ------------------------------------------------------------------ #
    _log("Aggregating Phase 1C real extreme-event attribution & solar (ssrd) ablation...")
    df_1c = pd.concat(
        [
            pd.read_parquet(CACHE_DIR / "chronos2_1c.parquet"),
            pd.read_parquet(CACHE_DIR / "timestral_1c.parquet"),
            pd.read_parquet(CACHE_DIR / "t0gamma_1c.parquet"),
            pd.read_parquet(CACHE_DIR / "lightgbm_1c.parquet"),
        ],
        ignore_index=True,
    )
    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("y")
        .rename_axis(["target", "site_code"])
        .reset_index()
        .dropna(subset=["y"])
    )
    df_1c = df_1c.merge(y_long, on=["target", "site_code"], how="inner")
    df_1c = df_1c.merge(
        ev_days_df.rename(columns={"date": "local_date"})[["local_date", "event_id", "event_type"]],
        on="local_date",
        how="left",
    )
    df_1c["site_group"] = df_1c["site_code"].map(meta["site_group"])
    df_1c["response_class"] = df_1c["site_code"].map(meta["response_class"])

    # 1C-1: Operational accuracy & SSRD ablation table by model x variant x event_type
    ablation_rows = []
    for (m_name, vname, etype), g in df_1c.groupby(["model", "variant", "event_type"]):
        rec = {
            "model": m_name,
            "variant": vname,
            "event_type": etype,
            "group": "all_sites",
            **_compute_metrics_block(g, meta["mean_kw"]),
        }
        # 2-hour battery peak-shaving capture on this event_type (top-4 half-hours = 2h peak window)
        # Forecast chooses top-4 half-hours of the day; compute share of true top-4 excess above daily median captured
        captures = []
        for (_, _), sd in g.groupby(["site_code", "local_date"]):
            if len(sd) < 44:
                continue
            y_v = sd["y"].to_numpy(dtype=float)
            p_v = sd["point"].to_numpy(dtype=float)
            med = float(np.median(y_v))
            true_top4 = np.argsort(y_v)[-4:]
            pred_top4 = np.argsort(p_v)[-4:]
            opt_shave = float(np.maximum(y_v[true_top4] - med, 0.0).sum())
            if opt_shave > 1e-6:
                act_shave = float(np.maximum(y_v[pred_top4] - med, 0.0).sum())
                captures.append(100.0 * act_shave / opt_shave)
        rec["battery_2h_capture_pct"] = round(float(np.mean(captures)), 2) if captures else np.nan
        ablation_rows.append(rec)
        # Also No-CHP vs CHP split
        for chp_lab, chp_mask in (
            ("no_chp", g["site_group"] != "on-site CHP"),
            ("on-site CHP", g["site_group"] == "on-site CHP"),
        ):
            sub_c = g.loc[chp_mask]
            if not sub_c.empty:
                ablation_rows.append(
                    {
                        "model": m_name,
                        "variant": vname,
                        "event_type": etype,
                        "group": chp_lab,
                        **_compute_metrics_block(sub_c, meta["mean_kw"]),
                        "battery_2h_capture_pct": np.nan,
                    }
                )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_DIR / "ssrd_extreme_ablation.csv", index=False)

    # 1C-2: Predicted vs Observed extreme-event uplift (F(era5) or F(ifs) vs F(neutral_15c))
    esd = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv")
    esd["local_date"] = pd.to_datetime(esd["date"]).dt.normalize()
    esd["obs_uplift_pct"] = 100.0 * (esd["kw"] / np.maximum(esd["ref_kw"], 1e-6) - 1.0)

    day_1c = (
        df_1c.groupby(
            ["model", "variant", "event_type", "event_id", "site_code", "site_group", "local_date"]
        )
        .agg(pred_mean=("point", "mean"), y_mean=("y", "mean"))
        .reset_index()
    )
    neu_1c = day_1c[day_1c["variant"] == "neutral_15c"][
        ["model", "site_code", "local_date", "pred_mean"]
    ].rename(columns={"pred_mean": "pred_neutral_15c"})
    attr = day_1c[day_1c["variant"].isin(["ifs", "era5", "era5_ssrd"])].merge(
        neu_1c, on=["model", "site_code", "local_date"], how="inner"
    )
    attr["pred_uplift_pct"] = 100.0 * (
        attr["pred_mean"] / np.maximum(attr["pred_neutral_15c"], 1e-6) - 1.0
    )
    attr = attr.merge(
        esd[["site_code", "local_date", "obs_uplift_pct", "degrees", "d_t_mean", "d_t_max"]],
        on=["site_code", "local_date"],
        how="left",
    )
    attr.to_csv(OUT_DIR / "real_event_site_day_attribution.csv", index=False)

    # Summarise predicted vs observed uplift by model x variant x event_type
    attr_sum_rows = []
    for (m_name, vname, etype), g in attr.groupby(["model", "variant", "event_type"]):
        g_obs = g.dropna(subset=["obs_uplift_pct"])
        by_site = g_obs.groupby("site_code")[["pred_uplift_pct", "obs_uplift_pct"]].mean()
        r_site = (
            float(by_site["pred_uplift_pct"].corr(by_site["obs_uplift_pct"]))
            if len(by_site) >= 5
            else np.nan
        )
        pred_m, pred_lo, pred_hi = _site_cluster_boot_ci(by_site["pred_uplift_pct"])
        obs_m, obs_lo, obs_hi = _site_cluster_boot_ci(by_site["obs_uplift_pct"])
        attr_sum_rows.append(
            {
                "model": m_name,
                "variant": vname,
                "event_type": etype,
                "n_site_days_matched": int(len(g_obs)),
                "n_sites": int(len(by_site)),
                "pred_uplift_pct": round(pred_m, 2),
                "pred_uplift_lo": round(pred_lo, 2),
                "pred_uplift_hi": round(pred_hi, 2),
                "obs_uplift_pct": round(obs_m, 2),
                "obs_uplift_lo": round(obs_lo, 2),
                "obs_uplift_hi": round(obs_hi, 2),
                "capture_ratio": round(pred_m / obs_m, 3) if abs(obs_m) > 0.1 else np.nan,
                "site_corr_r": round(r_site, 3) if np.isfinite(r_site) else np.nan,
            }
        )
    attr_sum_df = pd.DataFrame(attr_sum_rows)
    attr_sum_df.to_csv(OUT_DIR / "real_event_attribution.csv", index=False)

    _log("=== Phase 1B Counterfactual Heterogeneity Alignment (Non-CHP) ===")
    _log("\n" + het_df.to_string(index=False))
    _log("=== Phase 1C Real Extreme-Event Predicted vs Observed Uplift ===")
    _log("\n" + attr_sum_df.to_string(index=False))
    _log("=== Phase 1C Solar (ssrd) Ablation on Heatwaves (all_sites) ===")
    hw_ab = ablation_df[
        (ablation_df["event_type"] == "heatwave") & (ablation_df["group"] == "all_sites")
    ]
    _log(
        "\n"
        + hw_ab[
            [
                "model",
                "variant",
                "nmae_pct",
                "bias_pct",
                "peak16_20_bias_pct",
                "cov80_pct",
                "battery_2h_capture_pct",
            ]
        ].to_string(index=False)
    )

    return {
        "neutral_origins": [str(pd.Timestamp(o.target_day).date()) for o in neutral_origins],
        "extreme_event_days": len(ev_origins),
        "heterogeneity_alignment": het_df.to_dict(orient="records"),
        "real_event_attribution": attr_sum_df.to_dict(orient="records"),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG_PATH)
    panel = poc.load_panel(config)
    meta = _site_metadata(panel)
    meta.to_csv(OUT_DIR / "site_metadata_91.csv")

    s1a = run_phase_1a(panel, meta)
    s1bc = run_phase_1b_and_1c(panel, config, meta)

    summary = {
        "gpu_used": "GPU 1 (CUDA_VISIBLE_DEVICES=1)",
        "elapsed_seconds": round(time.time() - t0, 1),
        "n_sites": len(panel.sites),
        "phase_1a": s1a,
        "phase_1b_1c": s1bc,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _log(f"All Part 1 forecasting & counterfactual analyses complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
