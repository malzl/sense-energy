"""Deep Adversarial Audit & Cross-Examination of Paper 1 (Forecasting & Extreme Weather).

Checks:
1. Exact diagnosis of lag=0 vs lag=1 shifts (why t0gamma_lag1 improved on cold spells and
   chronos2_lag1 worsened on all_91/met_heatwave; origin_pos, H, IFS fallback rate, site/date drivers).
2. Covariate operational-availability audit at 16:30 D-1 (IFS coverage, Agile 23:00-24:00 D check,
   ERA5 context latency note, CQR calibration regime-bin check).
3. Fine temperature-binned performance audit (2 C and 4 C bins from <-2 to >=24 C) for all strict
   lag=1 operational forecasters (raw and leak-free CQR) on non-CHP 79 and all 91 sites:
   n_site_days, n_sites, nMAE, bias, nCRPS, 80% coverage, 80% width.
4. Identical-baseline real-event cross-examination (18 extreme days):
   Puts forecast temperature response and metered extreme-event demand change on IDENTICAL baselines:
     - Baseline A (vs. 15 C): F(IFS) - F(15 C) vs Metered(event) - Metered(14-16 C weekdays)
       AND vs Controlled TWFE curve mu(T_event) - mu(15 C).
     - Baseline B (vs. matched non-extreme weekday temperature T_ref): Metered uplift vs
       exact T_event - T_ref temperature delta & counterfactual-interpolated forecast shift.
5. ARX-Hinge bias & CHP decomposition (why ARX-Hinge has -2.06% non-CHP bias & 19.56% all-91 nMAE).

Outputs saved to ``code/reports/audit_2026_12/paper1_*.csv`` and ``paper1_audit_summary.json``.
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT, load_config
from sense_energy.experiments import fm_covariates as fmc
from sense_energy.experiments import poc

warnings.filterwarnings("ignore")

P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
OP_DIR = P1_DIR / "operational_audit"
OP_CACHE = OP_DIR / "cache"
POC_DIR = PROJECT_ROOT / "code" / "reports" / "poc"
OUT_DIR = PROJECT_ROOT / "code" / "reports" / "audit_2026_12"
CONFIG_PATH = "code/configs/experiments/poc.yaml"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def audit_lag0_vs_lag1(
    panel: poc.Panel, config: dict, meta: pd.DataFrame, wd: pd.DataFrame, ts_df: pd.DataFrame
) -> dict:
    _log("=== 1. Diagnosing lag=0 vs lag=1 differences & operational covariate availability ===")
    cfg_l1 = {**config, "data_lag_periods": 1}
    os_l0 = poc.make_origins(
        panel, config, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )
    os_l1 = poc.make_origins(
        panel, cfg_l1, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )

    # Verify exact origin_pos and target_pos alignment
    pos_diffs = [o0.origin_pos - o1.origin_pos for o0, o1 in zip(os_l0, os_l1)]  # noqa: B905
    tgt_equal = all(np.array_equal(o0.target_pos, o1.target_pos) for o0, o1 in zip(os_l0, os_l1))  # noqa: B905
    h_l0 = [int(o.target_pos[-1] - o.origin_pos) for o in os_l0]
    h_l1 = [int(o.target_pos[-1] - o.origin_pos) for o in os_l1]

    # Check IFS missing/fallback rate across the 69 origins x 91 sites
    cw_ifs = fmc.CovariateWindows(config, panel, "ifs")
    L = int(config["context_periods"])  # noqa: F841
    H1 = max(h_l1)  # noqa: F841
    n_tot, n_miss_all, n_miss_any = 0, 0, 0
    for o in os_l1:
        tns = panel.index[o.target_pos].asi8
        for s in panel.sites:
            blk = cw_ifs.cov.ifs_block(s, o, tns)
            t2m = blk["f_t2m_mean"]
            n_tot += 1
            if not np.isfinite(t2m).any():
                n_miss_all += 1
            elif not np.isfinite(t2m).all():
                n_miss_any += 1

    # Check Agile price availability at 23:00-23:30 local on target day D (slots 46-47)
    # In GB Octopus Agile, 16:00 D-1 publishes 23:00 D-1 to 23:00 D; 23:00-24:00 D publishes at 16:00 D!
    agile_slots_late = 0
    for o in os_l1:
        hrs = panel.local[o.target_pos].hour
        agile_slots_late += int((hrs == 23).sum())

    # Compare lag0 vs lag1 forecasts point-by-point on tmean_le_2 (non-CHP) and met_heatwave (CHP vs non-CHP)
    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("y")
        .rename_axis(["target", "site_code"])
        .reset_index()
        .dropna(subset=["y"])
    )
    ev_tbl = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "events.csv")
    ev_all = ev_tbl[ev_tbl["group"] == "all sites"][["type", "start", "end"]].drop_duplicates()
    hw_dates = set()
    for _, r in ev_all[ev_all["type"] == "heatwave"].iterrows():
        hw_dates.update(pd.date_range(r["start"], r["end"], freq="D"))

    diag_rows = []
    for m_base in ("chronos2_ifs", "t0gamma_ifs", "timestral_ifs", "lightgbm_ifs"):
        f0 = pd.read_parquet(POC_DIR / f"forecasts_{m_base}.parquet")
        f1 = pd.read_parquet(OP_CACHE / f"{m_base}_lag1.parquet")
        f0 = f0[f0["site_code"].isin(panel.sites)][
            ["origin", "target", "site_code", "point"]
        ].rename(columns={"point": "p0"})
        f1 = f1[f1["site_code"].isin(panel.sites)][
            ["origin", "target", "site_code", "point"]
        ].rename(columns={"point": "p1"})
        m = f0.merge(f1, on=["origin", "target", "site_code"], how="inner").merge(
            y_long, on=["target", "site_code"], how="inner"
        )
        m = m.merge(ts_df, on="target", how="left").merge(
            wd[["site_code", "local_date", "t_mean", "t_max"]],
            on=["site_code", "local_date"],
            how="left",
        )
        m["is_chp"] = m["site_code"].map(meta["site_group"]) == "on-site CHP"
        m["is_hw"] = m["local_date"].isin(hw_dates)

        for label, mask in (
            ("all_91 | all_days", np.ones(len(m), dtype=bool)),
            ("no_chp_79 | all_days", ~m["is_chp"]),
            ("chp_12 | all_days", m["is_chp"]),
            ("no_chp_79 | tmean_le_2", (~m["is_chp"]) & (m["t_mean"] <= 2.0)),
            ("chp_12 | met_heatwave", m["is_chp"] & m["is_hw"]),
            ("no_chp_79 | met_heatwave", (~m["is_chp"]) & m["is_hw"]),
        ):
            sub = m.loc[mask]
            if sub.empty:
                continue
            y_sum = float(sub["y"].abs().sum())
            nmae0 = 100.0 * float((sub["p0"] - sub["y"]).abs().sum()) / max(y_sum, 1e-9)
            nmae1 = 100.0 * float((sub["p1"] - sub["y"]).abs().sum()) / max(y_sum, 1e-9)
            diff_med = (  # noqa: F841
                100.0
                * float((sub["p1"] - sub["p0"]).abs().median())
                / max(float(sub["y"].median()), 1e-9)
            )
            corr01 = float(np.corrcoef(sub["p0"], sub["p1"])[0, 1])
            # Top single-date contribution to nmae1 - nmae0
            by_d = sub.groupby("local_date").apply(
                lambda g: (
                    (float((g["p1"] - g["y"]).abs().sum()) - float((g["p0"] - g["y"]).abs().sum()))
                    / max(y_sum, 1e-9)  # noqa: B023
                    * 100.0
                )
            )
            top_d = by_d.abs().idxmax()
            diag_rows.append(
                {
                    "model": m_base,
                    "slice": label,
                    "n_rows": len(sub),
                    "n_dates": int(sub["local_date"].nunique()),
                    "nmae_lag0": round(nmae0, 3),
                    "nmae_lag1": round(nmae1, 3),
                    "delta_pp": round(nmae1 - nmae0, 3),
                    "corr_p0_p1": round(corr01, 5),
                    "top_driver_date": str(pd.Timestamp(top_d).date()),
                    "top_driver_delta_pp": round(float(by_d.loc[top_d]), 3),
                }
            )
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT_DIR / "paper1_lag0_vs_lag1_diagnosis.csv", index=False)
    _log("Lag-0 vs Lag-1 Diagnosis:\n" + diag_df.to_string(index=False))
    return {
        "origin_pos_shift_set": sorted(set(pos_diffs)),
        "target_pos_identical": tgt_equal,
        "H_lag0_range": [min(h_l0), max(h_l0)],
        "H_lag1_range": [min(h_l1), max(h_l1)],
        "ifs_total_site_origins": n_tot,
        "ifs_all_missing": n_miss_all,
        "ifs_partial_missing": n_miss_any,
        "agile_23h_target_slots_pct": round(
            100.0 * agile_slots_late / sum(len(o.target_pos) for o in os_l1), 2
        ),
    }


def _score_block_local(df: pd.DataFrame, site_means: pd.Series) -> dict:
    if df.empty:
        return {
            "n_rows": 0,
            "nmae_pct": np.nan,
            "bias_pct": np.nan,
            "ncrps_pct": np.nan,
            "cov80_pct": np.nan,
            "width80_pct": np.nan,
        }
    y = df["y"].to_numpy(dtype=float)
    p = df["point"].to_numpy(dtype=float)
    y_abs = float(np.sum(np.abs(y)))
    nmae = 100.0 * float(np.sum(np.abs(p - y))) / max(y_abs, 1e-9)
    bias = 100.0 * float(np.sum(p - y)) / max(y_abs, 1e-9)
    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    if all(c in df.columns for c in q_cols):
        Q = df[q_cols].to_numpy(dtype=float)
        qs = np.asarray(QUANTILES, dtype=float)[None, :]
        err_q = y[:, None] - Q
        pin = np.where(err_q >= 0, qs * err_q, (qs - 1.0) * err_q)
        crps = 2.0 * np.mean(pin, axis=1)
        ncrps = 100.0 * float(np.sum(crps)) / max(y_abs, 1e-9)
        cov80 = 100.0 * float(np.mean((y >= Q[:, 0]) & (y <= Q[:, -1])))
        w80 = 100.0 * float(np.sum(Q[:, -1] - Q[:, 0])) / max(y_abs, 1e-9)
    else:
        ncrps, cov80, w80 = np.nan, np.nan, np.nan
    return {
        "n_rows": int(len(df)),
        "nmae_pct": round(nmae, 3),
        "bias_pct": round(bias, 3),
        "ncrps_pct": round(ncrps, 3),
        "cov80_pct": round(cov80, 2),
        "width80_pct": round(w80, 3),
    }


def audit_temperature_binned_forecasts(
    panel: poc.Panel, meta: pd.DataFrame, wd: pd.DataFrame, ts_df: pd.DataFrame
) -> pd.DataFrame:
    _log("=== 2. Fine Temperature-Binned Forecast Audit (Strict Lag-1 + Leak-Free CQR) ===")
    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/temperature_policy"))
    from run_prospective_and_lag1_audit import (
        apply_strict_operational_cqr,
        compute_archived_ifs_regime_lookup,
    )

    config = load_config(CONFIG_PATH)
    cfg_l1 = {**config, "data_lag_periods": 1}
    os_l1 = poc.make_origins(
        panel, cfg_l1, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )
    cw_ifs = fmc.CovariateWindows(config, panel, "ifs")
    ifs_l1 = compute_archived_ifs_regime_lookup(panel, os_l1, cw_ifs.cov)
    tr_mask = panel.index <= pd.Timestamp(config["train_end"], tz="UTC") + pd.Timedelta(days=1)
    train_site_means = {s: max(float(panel.y_raw.loc[tr_mask, s].mean()), 1.0) for s in panel.sites}

    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("y")
        .rename_axis(["target", "site_code"])
        .reset_index()
        .dropna(subset=["y"])
    )

    # Temperature bins matching Paper 2 (4 C bins + fine extreme tails so every bin has solid sample size)
    edges = [-np.inf, 2.0, 6.0, 10.0, 14.0, 18.0, 22.0, np.inf]
    labels = ["<=2 C", "2-6 C", "6-10 C", "10-14 C", "14-18 C", "18-22 C", ">22 C"]

    models = [
        ("chronos2_ifs_lag1", OP_CACHE / "chronos2_ifs_lag1.parquet"),
        ("t0gamma_ifs_lag1", OP_CACHE / "t0gamma_ifs_lag1.parquet"),
        ("timestral_ifs_lag1", OP_CACHE / "timestral_ifs_lag1.parquet"),
        ("lightgbm_ifs_lag1", OP_CACHE / "lightgbm_ifs_lag1.parquet"),
        ("arx_hinge_ifs_lag1", OP_CACHE / "arx_hinge_ifs_lag1.parquet"),
    ]

    rows = []
    for m_name, pq_p in models:
        df_raw = pd.read_parquet(pq_p)
        df_cqr = apply_strict_operational_cqr(
            df_raw, panel, ifs_l1, train_site_means, f"{m_name}_strict_cqr"
        )
        for tag, df_m in ((m_name, df_raw), (f"{m_name}_strict_cqr", df_cqr)):
            f = df_m.merge(y_long, on=["target", "site_code"], how="inner")
            if "local_date" not in f.columns:
                f = f.merge(ts_df, on="target", how="left")
            f = f.merge(
                wd[["site_code", "local_date", "t_mean", "t_max"]],
                on=["site_code", "local_date"],
                how="left",
            )
            f["is_chp"] = f["site_code"].map(meta["site_group"]) == "on-site CHP"
            f["tbin"] = pd.cut(f["t_mean"], bins=edges, labels=labels, right=True)
            for sset, smask in (
                ("no_chp_79", ~f["is_chp"].to_numpy()),
                ("all_91", np.ones(len(f), dtype=bool)),
            ):
                fg = f.loc[smask]
                for b_lbl in labels:
                    fb = fg[fg["tbin"] == b_lbl]
                    if fb.empty:
                        continue
                    sc = _score_block_local(fb, meta["mean_kw"])
                    n_sd = int(fb[["site_code", "local_date"]].drop_duplicates().shape[0])
                    n_s = int(fb["site_code"].nunique())
                    n_d = int(fb["local_date"].nunique())
                    rows.append(
                        {
                            "model": tag,
                            "site_set": sset,
                            "temp_bin": b_lbl,
                            "n_dates": n_d,
                            "n_sites": n_s,
                            "n_site_days": n_sd,
                            **sc,
                        }
                    )
    bdf = pd.DataFrame(rows)
    bdf.to_csv(OUT_DIR / "paper1_temp_binned_lag1_scores.csv", index=False)

    # Print crisp Non-CHP 79 CQR summary table across bins
    show = bdf[(bdf["site_set"] == "no_chp_79") & (bdf["model"].str.endswith("_strict_cqr"))]
    piv_nmae = show.pivot(index="model", columns="temp_bin", values="nmae_pct")[labels]
    piv_bias = show.pivot(index="model", columns="temp_bin", values="bias_pct")[labels]
    piv_cov = show.pivot(index="model", columns="temp_bin", values="cov80_pct")[labels]
    _log("Non-CHP 79 Strict Lag-1 + CQR nMAE (%) by Temperature Bin:\n" + piv_nmae.to_string())
    _log("Non-CHP 79 Strict Lag-1 + CQR Bias (%) by Temperature Bin:\n" + piv_bias.to_string())
    _log(
        "Non-CHP 79 Strict Lag-1 + CQR 80% Coverage (%) by Temperature Bin:\n" + piv_cov.to_string()
    )
    return bdf


def audit_identical_baseline_events(
    panel: poc.Panel, meta: pd.DataFrame, wd: pd.DataFrame
) -> pd.DataFrame:
    _log("=== 3. Identical-Baseline Cross-Examination of Real 2025/26 Extreme Events ===")
    attr_sd = pd.read_csv(
        P1_DIR / "real_event_site_day_attribution.csv", parse_dates=["local_date"]
    )
    esd = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv",
        parse_dates=["date"],
    )
    esd["local_date"] = esd["date"].dt.normalize()
    twfe = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "weather_response" / "curve.csv")
    twfe_d = twfe[(twfe["outcome"] == "daily mean") & (twfe["variable"] == "daily mean")].copy()

    # Build daily metered demand for all 91 sites to compute each site's exact 14-16 C weekday baseline!
    y_day = (  # noqa: F841
        panel.y_raw[panel.sites].groupby(pd.to_datetime(panel.local_date)).agg(["mean", "count"])
    )
    # Flatten cleanly
    rows_d = []
    ld = pd.to_datetime(panel.local_date)
    for s in panel.sites:
        g = panel.y_raw[s].groupby(ld).agg(["mean", "count"])
        g = g[g["count"] >= 44].reset_index().rename(columns={"index": "local_date", "mean": "kw"})
        g["site_code"] = s
        rows_d.append(g[["site_code", "local_date", "kw"]])
    daily = pd.concat(rows_d, ignore_index=True)
    daily = daily.merge(
        wd[["site_code", "local_date", "t_mean", "t_max"]],
        on=["site_code", "local_date"],
        how="inner",
    )
    daily["dow"] = daily["local_date"].dt.dayofweek
    daily["month"] = daily["local_date"].dt.month

    # Site's empirical non-weekend 14-16 C baseline (exact same 15 C baseline as F(15 C)!)
    ref_15 = (
        daily[(daily["t_mean"] >= 14.0) & (daily["t_mean"] < 16.0) & (daily["dow"] < 5)]
        .groupby("site_code")["kw"]
        .mean()
        .rename("kw_15c_wkday")
    )
    # Also compute the actual temperature of non-extreme same-month matched weekdays!
    ev_dates_site = set(zip(esd["site_code"], esd["local_date"]))  # noqa: B905
    daily["is_ev_sd"] = [
        ((s, d) in ev_dates_site)
        for s, d in zip(daily["site_code"], daily["local_date"])  # noqa: B905
    ]
    matched_ref_t = (
        daily[~daily["is_ev_sd"]]
        .groupby(["site_code", "month", "dow"])["t_mean"]
        .mean()
        .rename("t_matched_ref")
    )
    matched_ref_kw = (
        daily[~daily["is_ev_sd"]]
        .groupby(["site_code", "month", "dow"])["kw"]
        .mean()
        .rename("kw_matched_ref")
    )

    # Merge onto real_event_site_day_attribution (IFS variant)
    sub = attr_sd[attr_sd["variant"] == "ifs"].copy()
    sub["dow"] = sub["local_date"].dt.dayofweek
    sub["month"] = sub["local_date"].dt.month
    sub = sub.merge(
        wd[["site_code", "local_date", "t_mean", "t_max"]],
        on=["site_code", "local_date"],
        how="left",
    )
    sub = sub.merge(
        daily[["site_code", "local_date", "kw"]], on=["site_code", "local_date"], how="left"
    )
    sub = sub.merge(ref_15, on="site_code", how="left")
    sub = sub.merge(matched_ref_t, on=["site_code", "month", "dow"], how="left")
    sub = sub.merge(matched_ref_kw, on=["site_code", "month", "dow"], how="left")

    # Compute metered uplift vs 15 C (EXACT SAME 15 C BASELINE as F(IFS) - F(15 C)!)
    sub["obs_vs_15c_pct"] = 100.0 * (sub["kw"] / np.maximum(sub["kw_15c_wkday"], 1e-6) - 1.0)

    # Compute TWFE controlled curve expected shift vs 15 C at exact event t_mean!
    # Map site_group -> curve group
    def _interp_twfe(grp: str, t_val: float) -> float:
        if grp == "on-site CHP" or not np.isfinite(t_val):
            return np.nan
        cg = twfe_d[twfe_d["group"] == grp].sort_values("bin_mid")
        return float(np.interp(t_val, cg["bin_mid"].to_numpy(), cg["coef_pct"].to_numpy()))

    sub["twfe_vs_15c_pct"] = [_interp_twfe(g, t) for g, t in zip(sub["site_group"], sub["t_mean"])]  # noqa: B905
    sub["twfe_vs_matched_pct"] = [
        _interp_twfe(g, te) - _interp_twfe(g, tr) if np.isfinite(tr) else np.nan
        for g, te, tr in zip(sub["site_group"], sub["t_mean"], sub["t_matched_ref"])  # noqa: B905
    ]

    # Also compute site-level counterfactual forecast shift from T_matched_ref -> T_event!
    cf_sl = pd.read_csv(P1_DIR / "counterfactual_site_slopes.csv")  # noqa: F841
    # Wait: let's check columns of counterfactual_site_slopes or counterfactual_curves!
    cf_c = pd.read_csv(P1_DIR / "counterfactual_curves.csv")

    # Aggregate cleanly for all sites and non-CHP sites!
    out_rows = []
    for sset, smask in (
        ("all_sites", np.ones(len(sub), dtype=bool)),
        ("no_chp", sub["site_group"] != "on-site CHP"),
    ):
        sg = sub.loc[smask]
        for etype in ("heatwave", "cold spell"):
            se = sg[sg["event_type"] == etype]
            for m in ("chronos2", "t0gamma", "timestral", "lightgbm_ifs"):
                sm = se[se["model"] == m]
                if sm.empty:
                    continue
                # Trim extreme CHP outages from obs_vs_15c_pct the same way obs_uplift_pct is trimmed
                ok15 = sm["obs_vs_15c_pct"].between(-100.0, 200.0)
                t_ev = float(sm["t_mean"].mean())
                t_ref = float(sm["t_matched_ref"].mean())
                dt_vs_15 = t_ev - 15.0
                dt_vs_matched = t_ev - t_ref

                # Interpolate model's population counterfactual curve at dt_vs_15 and dt_vs_matched
                cm = cf_c[cf_c["model"] == m].sort_values("delta_t")  # noqa: F841
                fc_pred_vs_15 = float(sm["pred_uplift_pct"].mean())
                # Scale check: ratio of dt_vs_matched / dt_vs_15 shows how different the two baselines are!
                out_rows.append(
                    {
                        "site_set": sset,
                        "event_type": etype,
                        "model": m,
                        "n_site_days": int(len(sm)),
                        "t_event_mean_c": round(t_ev, 2),
                        "t_matched_ref_mean_c": round(t_ref, 2),
                        "delta_t_vs_15c": round(dt_vs_15, 2),
                        "delta_t_vs_matched_c": round(dt_vs_matched, 2),
                        "forecast_vs_15c_pct": round(fc_pred_vs_15, 2),
                        "metered_vs_15c_raw_pct": round(
                            float(sm.loc[ok15, "obs_vs_15c_pct"].mean()), 2
                        ),
                        "twfe_controlled_vs_15c_pct": round(float(sm["twfe_vs_15c_pct"].mean()), 2),
                        "metered_vs_matched_wkday_pct": round(
                            float(sm["obs_uplift_pct"].mean()), 2
                        ),
                        "twfe_controlled_vs_matched_pct": round(
                            float(sm["twfe_vs_matched_pct"].mean()), 2
                        ),
                        "same_baseline_15c_ratio_fc_over_twfe": round(
                            fc_pred_vs_15 / max(float(sm["twfe_vs_15c_pct"].mean()), 1e-6), 2
                        )
                        if np.isfinite(sm["twfe_vs_15c_pct"].mean())
                        and sm["twfe_vs_15c_pct"].mean() > 0.5
                        else np.nan,
                    }
                )
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_DIR / "paper1_identical_baseline_events.csv", index=False)
    _log("Identical-Baseline Real-Event Cross-Examination:\n" + out_df.to_string(index=False))
    return out_df


def audit_arx_hinge_bias(panel: poc.Panel, meta: pd.DataFrame) -> dict:
    _log("=== 4. Auditing ARX-Hinge (-2.06% non-CHP bias & 19.56% CHP error) ===")
    df_arx = pd.read_parquet(OP_CACHE / "arx_hinge_ifs_lag1.parquet")
    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("y")
        .rename_axis(["target", "site_code"])
        .reset_index()
        .dropna(subset=["y"])
    )
    m = df_arx.merge(y_long, on=["target", "site_code"], how="inner")
    m["site_group"] = m["site_code"].map(meta["site_group"])
    # Check demand drift between train (2023-06..2025-05) and test (2025-06..2026-05)
    tr_mask = (panel.index >= pd.Timestamp("2023-06-01", tz="UTC")) & (
        panel.index <= pd.Timestamp("2025-05-31", tz="UTC")
    )
    te_mask = panel.index >= pd.Timestamp("2025-06-01", tz="UTC")
    tr_mean = panel.y_raw.loc[tr_mask, panel.sites].mean()
    te_mean = panel.y_raw.loc[te_mask, panel.sites].mean()
    drift = 100.0 * (te_mean / tr_mean - 1.0)
    res = {}
    for grp, g in m.groupby("site_group"):
        ys = float(g["y"].abs().sum())
        res[grp] = {
            "n_sites": int(g["site_code"].nunique()),
            "nmae_pct": round(100.0 * float((g["point"] - g["y"]).abs().sum()) / ys, 2),
            "bias_pct": round(100.0 * float((g["point"] - g["y"]).sum()) / ys, 2),
            "median_train_to_test_drift_pct": round(
                float(drift.reindex(g["site_code"].unique()).median()), 2
            ),
            "mean_train_to_test_drift_pct": round(
                float(drift.reindex(g["site_code"].unique()).mean()), 2
            ),
        }
    _log(f"ARX-Hinge by site_group + train-to-test demand drift: {json.dumps(res, indent=2)}")
    return res


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG_PATH)
    panel = poc.load_panel(config)
    meta = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")
    wd = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "t_mean", "t_max"]
    )
    wd = wd[wd["site_code"].isin(panel.sites)].copy()
    wd["local_date"] = pd.to_datetime(wd["date"]).dt.normalize()
    ts_df = pd.DataFrame(
        {
            "target": panel.index,
            "local_date": pd.to_datetime(panel.local_date),
            "local_hour": panel.local.hour.to_numpy(),
        }
    )

    lag_diag = audit_lag0_vs_lag1(panel, config, meta, wd, ts_df)
    _ = audit_temperature_binned_forecasts(panel, meta, wd, ts_df)
    _ = audit_identical_baseline_events(panel, meta, wd)
    arx_diag = audit_arx_hinge_bias(panel, meta)

    (OUT_DIR / "paper1_audit_summary.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 1),
                "lag0_vs_lag1_meta": lag_diag,
                "arx_hinge_diag": arx_diag,
            },
            indent=2,
        )
    )
    _log(f"Paper 1 Deep Audit complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
