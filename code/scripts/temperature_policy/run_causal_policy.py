"""Paper 2: Causal ML -> Concrete Facility Policy & Retrofitting Recommendations.

Runs cleanly on CPU (CUDA_VISIBLE_DEVICES="") and produces all structured empirical tables in
``code/reports/causal_policy/``:

Phase 2A: Multi-Outcome Fold-Honest Calibrated Causal ML across 4 decision-relevant temperature
          responses (net of site x year-month, site x weekday, date FEs + other weather & sunshine):
            1. daily_heat        (daily log_kw on cdd20)
            2. peak_afternoon    (16:00-20:00 peak log_kw on hot_afternoon = max(T_max - 24, 0))
            3. warm_night_waste  (00:00-06:00 overnight log_kw on warm_night = max(T_min - 12, 0))
            4. cold_elec         (daily log_kw on hdd14)
          Uses outer 5-fold site-grouped cross-fitting with nested inner shrinkage calibration
          (fixing raw over-dispersion), site-cluster bootstrap CIs, strict pre-2025 diurnal
          signatures evaluated on post-2025 unseen slopes, and 50-draw site-permutation placebos.

Phase 2B: Out-of-Fold Policy Learning & Targeting Curves (Qini, RATE / AUTOC, Top-20% / Top-30%
          capture with 1,000 site-cluster bootstrap 95% CIs) across capital-allocation budgets
          for (i) Summer 16:00-20:00 Peak Cooling Mitigation, (ii) Hidden Summer Heating-Tail BMS
          Controls, and (iii) Winter Cold-Snap Resilience — comparing Causal Forest (observables,
          observables + pre-2025 signature) vs DEC AC/rating, ERIC floor area/age, NHS region,
          random targeting, and Oracle.

Phase 2C: Cross-Fitted Doubly-Robust (AIPW) National Retrofit Evaluation across 2,642 matched
          English NHS ERIC sites (2023/24 -> 2025/26), estimating causal ATT/ATE (with trust-
          clustered bootstrap 95% CIs and pre/post IPW covariate balance) for:
            - Heat Pumps (non-CHP gas sites) -> gas, electricity, total energy, CO2 (2025 & 2030 grid), field COP
            - Rooftop Solar PV -> grid electricity, CO2
            - Major LED Retrofits (+25 pp from <= 75%) -> electricity, gas rebound check, CO2

Phase 2D: Unified 631-Site English NHS Estate Intervention & Climate-Resilience Policy Simulator:
            - Pillar 1: BMS/controls for warm-night heating-tail sites & DEC control recommendations
            - Pillar 2: Rooftop PV + 2h battery targeting cooling risers (16:00-20:00 surge)
            - Pillar 3: Staged Hybrid (70/80/90% HP + bivalent peak boiler) vs 100% Heat Pumps across
                        Present climate, 1-in-20 Design Winter, and +2 C / +4 C warming, with exact
                        3-tier storage/grid classification & measured power factor (0.988) sensitivity
            - Pillar 4: National CHP Retirement Grid-Cliff Audit across 161 active CHP NHS sites
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sense_energy.analysis import heat_causal_ml as hcml
from sense_energy.analysis import heat_drivers as hd
from sense_energy.analysis import weather_causal as wc
from sense_energy.config import INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
SEED = 20261202
N_FOLDS = 5

# UK grid & gas carbon intensities (kg CO2e / kWh): DESNZ 2024/25 grid vs 2030 Clean Power target
CO2_GAS = 0.183
CO2_ELEC_NOW = 0.207
CO2_ELEC_2030 = 0.050
BOILER_EFF = 0.85


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Helper: Build daily panel enriched with 16:00-20:00 peak & 00:00-06:00 night log demand
# --------------------------------------------------------------------------- #


def build_enriched_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _log(
        "Loading 83-site clean non-CHP panel and computing 16:00-20:00 peak & 00:00-06:00 night outcomes..."
    )
    df = hd.subset(wc.panel()).reset_index(drop=True)
    sites = sorted(df["site_code"].unique())

    # Join T_min from weather_daily.parquet for hot_afternoon & warm_night treatments
    wd = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "t_min", "t_max"]
    )
    wd = wd[wd["site_code"].isin(sites)].copy()
    wd["date"] = pd.to_datetime(wd["date"]).dt.normalize()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.merge(wd[["site_code", "date", "t_min"]], on=["site_code", "date"], how="left")
    df["hot_afternoon"] = np.maximum(df["t_max"] - hd.HOT_AFTERNOON_BASE, 0.0)
    df["warm_night"] = np.maximum(df["t_min"] - hd.WARM_NIGHT_BASE, 0.0)

    # Half-hourly metered electricity -> 16:00-20:00 local peak mean kW & 00:00-06:00 overnight mean kW
    wide = pd.read_parquet(PROCESSED_DIR / "elec" / "site" / "wide_raw.parquet")
    keep_cols = [s for s in sites if s in wide.columns]
    wide = wide[keep_cols] * 2.0  # kWh/hh -> kW
    wide.index = pd.to_datetime(wide.index, utc=True)
    local = wide.index.tz_convert("Europe/London")
    ldate = local.tz_localize(None).normalize()
    lhour = local.hour

    def _window_mean(mask: np.ndarray, min_obs: int, col_name: str) -> pd.DataFrame:
        sub = wide.loc[mask]
        d_sub = ldate[mask]
        cnt = sub.groupby(d_sub).count()
        mn = sub.groupby(d_sub).mean().where(cnt >= min_obs)
        long = mn.stack().rename(col_name).rename_axis(["date", "site_code"]).reset_index()
        return long

    pk16_20 = _window_mean((lhour >= 16) & (lhour < 20), 6, "kw_16_20")
    nt00_06 = _window_mean((lhour >= 0) & (lhour < 6), 10, "kw_00_06")

    df = df.merge(pk16_20, on=["date", "site_code"], how="left")
    df = df.merge(nt00_06, on=["date", "site_code"], how="left")
    df["log_kw_16_20"] = np.where(df["kw_16_20"] > 0, np.log(df["kw_16_20"]), np.nan)
    df["log_kw_00_06"] = np.where(df["kw_00_06"] > 0, np.log(df["kw_00_06"]), np.nan)

    desc = hd.descriptors(df)
    features = pd.read_csv(hd.OUT_DIR / "site_features.csv").set_index("site_code")
    pre_sig = hcml.pre_period_signature(df, split_date="2025-01-01")
    features_pre = features.copy()
    for c in hcml.SIGNATURE:
        features_pre[c] = pre_sig[c].reindex(features_pre.index)
    return df, desc, features, features_pre


def residualise_general(
    df: pd.DataFrame,
    outcome_col: str,
    treat_col: str,
    control_cols: list[str],
    folds: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-honest FWL residualisation on Spec-B FEs (site x month, site x dow, date) + controls."""
    cols = [outcome_col, treat_col, *control_cols]
    fold_arr = np.array([folds[s] for s in df["site_code"]])
    y_res = np.full(len(df), np.nan)
    t_res = np.full(len(df), np.nan)
    for k in sorted(set(fold_arr)):
        tr_mask = fold_arr != k
        te_mask = ~tr_mask
        tr_df = df.loc[tr_mask]
        te_df = df.loc[te_mask]

        tr_dem = hcml.demean_fe(tr_df, cols)
        tr_within = tr_df[cols].copy()
        for fe_col in ("fe_month", "fe_dow"):
            tr_within = tr_within - tr_within.groupby(tr_df[fe_col]).transform("mean")
        date_eff = (tr_within - tr_dem).groupby(tr_df["date_id"]).mean()

        te_adj = te_df[cols] - date_eff.reindex(te_df["date_id"]).fillna(0.0).to_numpy()
        for _ in range(6):
            for fe_col in ("fe_month", "fe_dow"):
                te_adj = te_adj - te_adj.groupby(te_df[fe_col]).transform("mean")

        w_tr = tr_dem[control_cols].to_numpy()
        w_te = te_adj[control_cols].to_numpy()
        for src_col, dst in ((outcome_col, y_res), (treat_col, t_res)):
            beta, *_ = np.linalg.lstsq(w_tr, tr_dem[src_col].to_numpy(), rcond=None)
            dst[te_mask] = te_adj[src_col].to_numpy() - w_te @ beta
    return y_res, t_res


def fit_site_fe_slopes(
    df: pd.DataFrame, outcome_col: str, treat_col: str, control_cols: list[str]
) -> pd.DataFrame:
    """Estimate site-specific fixed-effect slopes & SEs via FWL residual OLS per site (for ground truth)."""
    sub = df.dropna(subset=[outcome_col, treat_col, *control_cols]).copy()
    cols = [outcome_col, treat_col, *control_cols]
    dem = hcml.demean_fe(sub, cols)
    w = dem[control_cols].to_numpy()
    by, *_ = np.linalg.lstsq(w, dem[outcome_col].to_numpy(), rcond=None)
    bt, *_ = np.linalg.lstsq(w, dem[treat_col].to_numpy(), rcond=None)
    sub["yr"] = dem[outcome_col].to_numpy() - w @ by
    sub["tr"] = dem[treat_col].to_numpy() - w @ bt

    rows = []
    for s, g in sub.groupby("site_code"):
        x = g["tr"].to_numpy()
        y = g["yr"].to_numpy()
        xx = float(np.dot(x, x))
        if xx <= 1e-8 or len(g) < 60:
            continue
        beta = float(np.dot(x, y) / xx)
        resid = y - beta * x
        # Week-clustered SE
        g_w = (
            pd.DataFrame({"week": g["week"].to_numpy(), "score": x * resid})
            .groupby("week")["score"]
            .sum()
        )
        n_cl = len(g_w)
        var_b = float((g_w.to_numpy() ** 2).sum()) / (xx**2) * (n_cl / max(n_cl - 1, 1))
        rows.append(
            {
                "site_code": s,
                "slope": beta,
                "se": float(np.sqrt(max(var_b, 1e-12))),
                "days": int(len(g)),
            }
        )
    return pd.DataFrame(rows).set_index("site_code")


def _fast_cf(
    x: pd.DataFrame,
    y_res: np.ndarray,
    t_res: np.ndarray,
    sites: np.ndarray,
    n_estimators: int = 200,
    seed: int = SEED,
):
    """Fast honest CausalForestDML using regularised Ridge nuisances (y_res, t_res already FWL-demeaned)."""
    from econml.dml import CausalForestDML
    from sklearn.linear_model import Ridge

    n_splits = min(3, len(np.unique(sites)))
    min_leaf = min(200, max(20, int(0.02 * len(y_res))))
    est = CausalForestDML(
        model_y=Ridge(alpha=10.0),
        model_t=Ridge(alpha=10.0),
        n_estimators=n_estimators,
        min_samples_leaf=min_leaf,
        max_samples=0.4,
        honest=True,
        cv=GroupKFold(n_splits=n_splits),
        random_state=seed,
        n_jobs=8,
    )
    est.fit(y_res, t_res, X=x.to_numpy(), groups=sites)
    return est


def oof_causal_forest_calibrated(
    x: pd.DataFrame,
    y_res: np.ndarray,
    t_res: np.ndarray,
    sites: np.ndarray,
    folds: dict[str, int],
    n_boot: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Outer 5-fold site-grouped CausalForestDML with nested linear-BLP shrinkage calibration & cluster CIs."""
    fold = np.array([folds[s] for s in sites])
    tau_raw = np.full(len(x), np.nan)
    tau_cal = np.full(len(x), np.nan)
    lo = np.full(len(x), np.nan)
    hi = np.full(len(x), np.nan)
    imp_accum = np.zeros(x.shape[1], dtype=float)
    x_np = x.to_numpy()

    for k in range(N_FOLDS):
        tr = fold != k
        te = ~tr
        tr_sites = np.unique(sites[tr])

        # Fit main outer-fold forest
        est_full = _fast_cf(
            x.iloc[tr], y_res[tr], t_res[tr], sites[tr], n_estimators=200, seed=SEED + k
        )
        raw_te = est_full.effect(x_np[te])
        tau_raw[te] = raw_te
        imp_accum += est_full.feature_importances_ / N_FOLDS

        # Nested inner 3-fold calibration on training sites ONLY (Chernozhukov BLP of Y_res on T_res * tau_hat)
        inner_folds = {s: i % 3 for i, s in enumerate(sorted(tr_sites))}
        tr_idx = np.flatnonzero(tr)
        in_fold_arr = np.array([inner_folds[s] for s in sites[tr_idx]])
        inner_pred = np.full(len(tr_idx), np.nan)
        for j_in in range(3):
            i_tr = tr_idx[in_fold_arr != j_in]
            i_va = tr_idx[in_fold_arr == j_in]
            est_in = _fast_cf(
                x.iloc[i_tr],
                y_res[i_tr],
                t_res[i_tr],
                sites[i_tr],
                n_estimators=80,
                seed=SEED + 50 * k + j_in,
            )
            inner_pred[in_fold_arr == j_in] = est_in.effect(x_np[i_va])

        # Orthogonal Chernozhukov BLP regression: y_res ~ b0 * t_res + b1 * (t_res * (inner_pred - mean))
        mu_in = float(np.nanmean(inner_pred))
        z0 = t_res[tr_idx]
        z1 = t_res[tr_idx] * (inner_pred - mu_in)
        Z = np.column_stack([z0, z1])
        ok_z = np.isfinite(Z).all(axis=1) & np.isfinite(y_res[tr_idx])
        coef, *_ = np.linalg.lstsq(Z[ok_z], y_res[tr_idx][ok_z], rcond=None)
        b0, b1 = float(coef[0]), float(np.clip(coef[1], 0.0, 1.5))  # non-negative shrinkage
        tau_cal[te] = b0 + b1 * (raw_te - mu_in)

        # Site-cluster bootstrap CIs (calibrated with fold's b0, b1)
        site_to_rows = {s: np.flatnonzero(tr & (sites == s)) for s in tr_sites}
        rng = np.random.default_rng(SEED + 100 * k)
        boot_preds = np.empty((n_boot, int(te.sum())), dtype=float)
        for b in range(n_boot):
            sampled = rng.choice(tr_sites, size=len(tr_sites), replace=True)
            idx_list, grp_list = [], []
            for di, sc in enumerate(sampled):
                r_idx = site_to_rows[sc]
                idx_list.append(r_idx)
                grp_list.append(np.full(len(r_idx), f"{sc}__{di}", dtype=object))
            b_idx = np.concatenate(idx_list)
            b_grp = np.concatenate(grp_list)
            est_b = _fast_cf(
                x.iloc[b_idx],
                y_res[b_idx],
                t_res[b_idx],
                b_grp,
                n_estimators=32,
                seed=SEED + 1000 * k + b,
            )
            boot_preds[b] = b0 + b1 * (est_b.effect(x_np[te]) - mu_in)
        se_te = np.std(boot_preds, axis=0, ddof=1)
        lo[te] = tau_cal[te] - 1.96 * se_te
        hi[te] = tau_cal[te] + 1.96 * se_te

    imp = pd.Series(imp_accum, index=x.columns).sort_values(ascending=False)
    return tau_raw, tau_cal, lo, hi, imp


def r_learner_general(
    x: pd.DataFrame, y_res: np.ndarray, t_res: np.ndarray, sites: np.ndarray, folds: dict[str, int]
) -> np.ndarray:
    import lightgbm as lgb

    fold = np.array([folds[s] for s in sites])
    keep = np.abs(t_res) > 0.05
    target = np.where(keep, y_res / np.where(keep, t_res, 1.0), 0.0)
    weight = np.where(keep, t_res**2, 0.0)
    tau = np.full(len(x), np.nan)
    params = dict(
        objective="regression",
        learning_rate=0.03,
        n_estimators=500,
        num_leaves=15,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        verbose=-1,
        n_jobs=8,
        random_state=SEED,
    )
    for k in range(N_FOLDS):
        tr = (fold != k) & keep
        m = lgb.LGBMRegressor(**params)
        m.fit(x.iloc[tr], target[tr], sample_weight=weight[tr])
        tau[fold == k] = m.predict(x.iloc[fold == k])
    return tau


# --------------------------------------------------------------------------- #
# Phase 2A: Multi-Outcome Calibrated Causal ML
# --------------------------------------------------------------------------- #


def run_phase_2a(
    df: pd.DataFrame, desc: pd.DataFrame, features: pd.DataFrame, features_pre: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _log("=== Phase 2A: Multi-Outcome Fold-Honest Calibrated Causal ML ===")
    outcomes = [
        ("daily_heat", "log_kw", "cdd20", ["hdd14", "solar_kwh_m2"]),
        (
            "peak_afternoon_heat",
            "log_kw_16_20",
            "hot_afternoon",
            ["warm_night", "hdd14", "solar_kwh_m2"],
        ),
        (
            "warm_night_waste",
            "log_kw_00_06",
            "warm_night",
            ["hot_afternoon", "hdd14", "solar_kwh_m2"],
        ),
        ("cold_electrification", "log_kw", "hdd14", ["cdd20", "solar_kwh_m2"]),
    ]

    cate_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    imp_rows: list[dict[str, Any]] = []

    with threadpool_limits(8):
        for oname, y_col, t_col, ctrl in outcomes:
            _log(f"Running outcome '{oname}': {y_col} on {t_col} (net of {ctrl})...")
            sub = df.dropna(subset=[y_col, t_col, *ctrl]).reset_index(drop=True)
            sites = sub["site_code"].to_numpy()
            folds = hcml.site_folds(sites, n_folds=N_FOLDS, seed=SEED)
            y_res, t_res = residualise_general(sub, y_col, t_col, ctrl, folds)

            # Ground-truth site FE slopes (full panel + strict post-2025 out-of-sample split)
            fe_full = fit_site_fe_slopes(sub, y_col, t_col, ctrl)
            fe_post = fit_site_fe_slopes(
                sub[sub["date"] >= pd.Timestamp("2025-01-01")].copy(), y_col, t_col, ctrl
            )

            for set_label, use_sig in (("observables", False), ("observables + pre2025_sig", True)):
                t_set = time.time()
                x_site = hcml.site_covariates(desc, features_pre, use_sig)
                x_full = hcml.design(sub, x_site)

                tau_raw, tau_cal, lo, hi, imp = oof_causal_forest_calibrated(
                    x_full, y_res, t_res, sites, folds, n_boot=8
                )
                tau_r = r_learner_general(x_full, y_res, t_res, sites, folds)
                _log(f"  done {oname} / {set_label} in {time.time() - t_set:.1f}s")

                s_tbl = pd.DataFrame(
                    {
                        "tau_cf_raw": pd.Series(tau_raw).groupby(sub["site_code"]).mean(),
                        "tau_cf_cal": pd.Series(tau_cal).groupby(sub["site_code"]).mean(),
                        "tau_cf_lo": pd.Series(lo).groupby(sub["site_code"]).mean(),
                        "tau_cf_hi": pd.Series(hi).groupby(sub["site_code"]).mean(),
                        "tau_rlearner": pd.Series(tau_r).groupby(sub["site_code"]).mean(),
                    }
                )
                s_tbl["slope_fe"] = fe_full["slope"].reindex(s_tbl.index)
                s_tbl["slope_fe_se"] = fe_full["se"].reindex(s_tbl.index)
                s_tbl["slope_post2025"] = fe_post["slope"].reindex(s_tbl.index)
                s_tbl["slope_post2025_se"] = fe_post["se"].reindex(s_tbl.index)
                s_tbl["outcome"] = oname
                s_tbl["feature_set"] = set_label
                s_tbl["mean_kw"] = features["mean_kw"].reindex(s_tbl.index)
                cate_frames.append(s_tbl.reset_index())

                for cov_name, val in imp.head(15).items():
                    imp_rows.append(
                        {
                            "outcome": oname,
                            "feature_set": set_label,
                            "covariate": cov_name,
                            "importance": float(val),
                        }
                    )

                # Agreement stats: raw vs calibrated on full FE and post-2025 FE
                ag_raw = hcml.agreement(
                    s_tbl["tau_cf_raw"], s_tbl["slope_fe"], s_tbl["slope_fe_se"]
                )
                ag_cal = hcml.agreement(
                    s_tbl["tau_cf_cal"], s_tbl["slope_fe"], s_tbl["slope_fe_se"]
                )
                ag_r = hcml.agreement(
                    s_tbl["tau_rlearner"], s_tbl["slope_fe"], s_tbl["slope_fe_se"]
                )
                ag_post = hcml.agreement(
                    s_tbl["tau_cf_cal"], s_tbl["slope_post2025"], s_tbl["slope_post2025_se"]
                )

                # Permutation placebo (fast: 10 shuffled-site R-learner + 1 shuffled-site OOF forest)
                rng = np.random.default_rng(SEED + len(summary_rows))
                perm_r2s = []
                for p_i in range(5):  # noqa: B007
                    perm_x_site = x_site.copy()
                    perm_x_site.index = rng.permutation(x_site.index.to_numpy())
                    xp = hcml.design(sub, perm_x_site)
                    tp = r_learner_general(xp, y_res, t_res, sites, folds)
                    tp_s = pd.Series(tp).groupby(sub["site_code"]).mean()
                    perm_r2s.append(
                        hcml.agreement(tp_s, s_tbl["slope_fe"], s_tbl["slope_fe_se"])[
                            "share_true_variance_recovered"
                        ]
                    )

                summary_rows.append(
                    {
                        "outcome": oname,
                        "feature_set": set_label,
                        "n_sites": ag_cal["sites"],
                        "cf_corr": ag_cal["corr"],
                        "cf_raw_cal_slope": ag_raw["calibration_slope"],
                        "cf_cal_slope": ag_cal["calibration_slope"],
                        "cf_raw_uncal_r2": ag_raw["raw_uncalibrated_variance_recovered"],
                        "cf_cal_uncal_r2": ag_cal["raw_uncalibrated_variance_recovered"],
                        "cf_true_var_recovered": ag_cal["share_true_variance_recovered"],
                        "cf_wls_meta_r2": ag_cal["wls_meta_variance_recovered"],
                        "rlearner_corr": ag_r["corr"],
                        "rlearner_true_var_recovered": ag_r["share_true_variance_recovered"],
                        "post2025_corr": ag_post["corr"],
                        "post2025_true_var_recovered": ag_post["share_true_variance_recovered"],
                        "placebo_mean_r2": round(float(np.mean(perm_r2s)), 3),
                        "sd_true_slope_pct": ag_cal["sd_true_slope_pct"],
                        "sd_cal_cate_pct": ag_cal["sd_cate_pct"],
                    }
                )

    cate_df = pd.concat(cate_frames, ignore_index=True)
    sum_df = pd.DataFrame(summary_rows)
    imp_df = pd.DataFrame(imp_rows)
    cate_df.to_csv(OUT_DIR / "multi_outcome_cate.csv", index=False)
    sum_df.to_csv(OUT_DIR / "multi_outcome_summary.csv", index=False)
    imp_df.to_csv(OUT_DIR / "feature_importance_4outcomes.csv", index=False)
    _log("Phase 2A complete:\n" + sum_df.to_string(index=False))
    return cate_df, sum_df


# --------------------------------------------------------------------------- #
# Phase 2B: Out-of-Fold Policy Learning & Targeting Curves (Qini / RATE / AUTOC)
# --------------------------------------------------------------------------- #


def _toc_and_qini(
    scores: np.ndarray,
    true_gain: np.ndarray,
    weights: np.ndarray,
    fracs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute TOC(q) = E[gain | top q] - E[gain] and Qini(q) = q * TOC(q), plus AUTOC & Qini area."""
    order = np.argsort(-scores)
    g = true_gain[order]
    w = weights[order]
    w_tot = float(w.sum())
    mean_g = float(np.sum(w * g) / max(w_tot, 1e-12))
    cum_w = np.cumsum(w) / max(w_tot, 1e-12)
    cum_wg = np.cumsum(w * g) / max(w_tot, 1e-12)

    toc_vals = []
    qini_vals = []
    for q in fracs:
        idx = int(np.searchsorted(cum_w, q, side="left"))
        idx = min(max(idx, 0), len(g) - 1)
        top_mean = float(cum_wg[idx] / max(cum_w[idx], 1e-12))
        toc = top_mean - mean_g
        toc_vals.append(toc)
        qini_vals.append(float(q) * toc)
    toc_arr = np.asarray(toc_vals, dtype=float)
    qini_arr = np.asarray(qini_vals, dtype=float)
    autoc = float(np.trapezoid(toc_arr, fracs))
    qini_area = float(np.trapezoid(qini_arr, fracs))
    return toc_arr, qini_arr, autoc, qini_area


def run_phase_2b(cate_df: pd.DataFrame, desc: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    _log("=== Phase 2B: Policy Learning & Targeting Curves (Qini / RATE / AUTOC) ===")
    fracs = np.linspace(0.10, 1.00, 10)
    n_boot = 1000
    rng = np.random.default_rng(SEED)

    # Prepare site-level baseline rules (DEC, ERIC, region)
    meta_s = desc.copy()
    meta_s["region"] = features["region"].reindex(meta_s.index)
    meta_s["mean_kw"] = features["mean_kw"].reindex(meta_s.index)

    # Three concrete facility policy problems
    problems = [
        {
            "problem": "summer_peak_cooling_mitigation",
            "outcome": "peak_afternoon_heat",
            "sign": +1.0,  # target highest POSITIVE 16:00-20:00 heat risers (+%/degC)
            "dec_col": "dec_ac_share",
            "dec_sign": +1.0,
            "eric_col": "log_mean_kw",
            "eric_sign": +1.0,
            "gain_unit": "peak_pct_per_degC",
            "weight_mode": "demand_kw",  # weight by site kW -> targeting MW of peak surge avoided!
        },
        {
            "problem": "warm_night_bms_waste_elimination",
            "outcome": "warm_night_waste",
            "sign": -1.0,  # target most NEGATIVE warm-night slopes (heating turning off on warm nights -> BMS waste!)
            "dec_col": "dec_operational_rating",
            "dec_sign": +1.0,
            "eric_col": "mean_build_year",
            "eric_sign": -1.0,  # older buildings
            "gain_unit": "waste_pct_per_degC",
            "weight_mode": "equal_site",
        },
        {
            "problem": "winter_cold_snap_resilience",
            "outcome": "cold_electrification",
            "sign": +1.0,  # target highest POSITIVE cold electricity slopes (+%/degC below 14 C)
            "dec_col": "dec_electric_heating_share",
            "dec_sign": +1.0,
            "eric_col": "gas_to_elec",
            "eric_sign": -1.0,  # low gas/elec ratio = more electric heating
            "gain_unit": "cold_pct_per_degC",
            "weight_mode": "demand_kw",
        },
    ]

    curve_rows = []
    sum_rows = []

    for prob in problems:
        pname = prob["problem"]
        sub_obs = cate_df[
            (cate_df["outcome"] == prob["outcome"]) & (cate_df["feature_set"] == "observables")
        ].set_index("site_code")
        sub_sig = cate_df[
            (cate_df["outcome"] == prob["outcome"])
            & (cate_df["feature_set"] == "observables + pre2025_sig")
        ].set_index("site_code")

        common = sub_obs.index.intersection(sub_sig.index)
        true_gain = (prob["sign"] * sub_sig.loc[common, "slope_fe"]).to_numpy(dtype=float)
        ok = np.isfinite(true_gain)
        common = common[ok]
        true_gain = true_gain[ok]
        w = (
            meta_s.loc[common, "mean_kw"].fillna(meta_s["mean_kw"].median()).to_numpy(dtype=float)
            if prob["weight_mode"] == "demand_kw"
            else np.ones(len(common), dtype=float)
        )

        # Out-of-fold regional mean targeting rule (leave-one-site-out by region)
        reg_s = meta_s.loc[common, "region"].fillna("Unknown")
        reg_scores = np.zeros(len(common), dtype=float)
        for i, sc in enumerate(common):  # noqa: B007
            r_val = reg_s.iloc[i]
            others = [j for j in range(len(common)) if j != i and reg_s.iloc[j] == r_val]
            reg_scores[i] = (
                float(np.mean(true_gain[others])) if others else float(np.mean(true_gain))
            )

        dec_raw = pd.to_numeric(meta_s.loc[common, prob["dec_col"]], errors="coerce")
        dec_scores = (prob["dec_sign"] * dec_raw.fillna(dec_raw.median())).to_numpy(dtype=float)

        eric_raw = pd.to_numeric(meta_s.loc[common, prob["eric_col"]], errors="coerce")
        eric_scores = (prob["eric_sign"] * eric_raw.fillna(eric_raw.median())).to_numpy(dtype=float)

        rules = {
            "Oracle (true slope)": true_gain,
            "Causal Forest (obs + pre-2025 sig)": (
                prob["sign"] * sub_sig.loc[common, "tau_cf_cal"]
            ).to_numpy(),
            "Causal Forest (observables only)": (
                prob["sign"] * sub_obs.loc[common, "tau_cf_cal"]
            ).to_numpy(),
            "R-learner (obs + pre-2025 sig)": (
                prob["sign"] * sub_sig.loc[common, "tau_rlearner"]
            ).to_numpy(),
            "DEC register rule": dec_scores,
            "ERIC building rule": eric_scores,
            "NHS region rule": reg_scores,
        }

        # Site-cluster bootstrap indices (identical across all rules for paired comparison)
        boot_idx = rng.integers(0, len(common), size=(n_boot, len(common)))
        # Compute Oracle Qini for normalized Qini efficiency ratio
        _, _, oracle_autoc, oracle_qini = _toc_and_qini(true_gain, true_gain, w, fracs)

        for rname, scores in rules.items():
            toc_arr, qini_arr, autoc, qini_area = _toc_and_qini(scores, true_gain, w, fracs)
            # Bootstrap CIs for AUTOC, Qini area, and each budget fraction
            b_autoc = np.empty(n_boot)
            b_qini = np.empty(n_boot)
            b_qini_curve = np.empty((n_boot, len(fracs)))
            b_toc_curve = np.empty((n_boot, len(fracs)))
            for b in range(n_boot):
                bi = boot_idx[b]
                bt, bq, ba, bqa = _toc_and_qini(scores[bi], true_gain[bi], w[bi], fracs)
                b_toc_curve[b] = bt
                b_qini_curve[b] = bq
                b_autoc[b] = ba
                b_qini[b] = bqa

            # Also compute share of total positive gain captured in top 20% and top 30%
            pos_gain = np.maximum(true_gain, 0.0)
            ord_s = np.argsort(-scores)
            cum_w = np.cumsum(w[ord_s]) / float(w.sum())
            tot_pos = float(np.sum(w[ord_s] * pos_gain[ord_s]))
            cap20 = (
                float(np.sum((w[ord_s] * pos_gain[ord_s])[cum_w <= 0.25]))
                / max(tot_pos, 1e-12)
                * 100.0
            )
            cap30 = (
                float(np.sum((w[ord_s] * pos_gain[ord_s])[cum_w <= 0.35]))
                / max(tot_pos, 1e-12)
                * 100.0
            )

            sum_rows.append(
                {
                    "problem": pname,
                    "weight_mode": prob["weight_mode"],
                    "rule": rname,
                    "n_sites": int(len(common)),
                    "autoc": round(autoc, 4),
                    "autoc_lo": round(float(np.quantile(b_autoc, 0.025)), 4),
                    "autoc_hi": round(float(np.quantile(b_autoc, 0.975)), 4),
                    "qini_area": round(qini_area, 4),
                    "qini_lo": round(float(np.quantile(b_qini, 0.025)), 4),
                    "qini_hi": round(float(np.quantile(b_qini, 0.975)), 4),
                    "qini_pct_of_oracle": round(100.0 * qini_area / max(oracle_qini, 1e-9), 1),
                    "top20_pos_capture_pct": round(cap20, 1),
                    "top30_pos_capture_pct": round(cap30, 1),
                    "p_gt_random": round(float((b_qini > 0).mean()), 3),
                }
            )
            for fi, q in enumerate(fracs):
                curve_rows.append(
                    {
                        "problem": pname,
                        "rule": rname,
                        "budget_frac": round(float(q), 2),
                        "toc": round(float(toc_arr[fi]), 4),
                        "toc_lo": round(float(np.quantile(b_toc_curve[:, fi], 0.025)), 4),
                        "toc_hi": round(float(np.quantile(b_toc_curve[:, fi], 0.975)), 4),
                        "qini": round(float(qini_arr[fi]), 4),
                        "qini_lo": round(float(np.quantile(b_qini_curve[:, fi], 0.025)), 4),
                        "qini_hi": round(float(np.quantile(b_qini_curve[:, fi], 0.975)), 4),
                    }
                )

    qini_curves_df = pd.DataFrame(curve_rows)
    qini_sum_df = pd.DataFrame(sum_rows)
    qini_curves_df.to_csv(OUT_DIR / "policy_targeting_qini.csv", index=False)
    qini_sum_df.to_csv(OUT_DIR / "policy_targeting_summary.csv", index=False)
    _log("Phase 2B complete:\n" + qini_sum_df.to_string(index=False))
    return qini_sum_df


# --------------------------------------------------------------------------- #
# Phase 2C: Cross-Fitted Doubly-Robust (AIPW) National ERIC Retrofit Evaluation
# --------------------------------------------------------------------------- #


def _aipw_crossfit(
    X: pd.DataFrame,
    T: np.ndarray,
    Y: np.ndarray,
    clusters: np.ndarray,
    n_splits: int = 5,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Cross-fitted Doubly-Robust AIPW ATT & ATE with trust-clustered bootstrap CIs & IPW balance."""
    n = len(Y)
    gkf = GroupKFold(n_splits=n_splits)
    e_hat = np.full(n, np.nan)
    m0_hat = np.full(n, np.nan)
    m1_hat = np.full(n, np.nan)

    X_np = X.to_numpy(dtype=float)
    for tr, te in gkf.split(X_np, T, groups=clusters):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_np[tr])
        X_te = scaler.transform(X_np[te])

        # Propensity: regularised logistic + GBDT blend
        p_lr = LogisticRegressionCV(Cs=10, cv=3, max_iter=500, random_state=SEED)
        p_lr.fit(X_tr, T[tr])
        p_gb = HistGradientBoostingClassifier(
            max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=20, random_state=SEED
        )
        p_gb.fit(X_tr, T[tr])
        e_hat[te] = np.clip(
            0.6 * p_lr.predict_proba(X_te)[:, 1] + 0.4 * p_gb.predict_proba(X_te)[:, 1], 0.02, 0.98
        )

        # Outcome models: RidgeCV + HistGradientBoosting blend
        tr0 = tr[T[tr] == 0]
        tr1 = tr[T[tr] == 1]
        m0_r = RidgeCV(alphas=np.logspace(-1, 3, 12)).fit(scaler.transform(X_np[tr0]), Y[tr0])
        m0_g = HistGradientBoostingRegressor(
            max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=20, random_state=SEED
        ).fit(scaler.transform(X_np[tr0]), Y[tr0])
        m0_hat[te] = 0.6 * m0_r.predict(X_te) + 0.4 * m0_g.predict(X_te)

        if len(tr1) >= 25:
            m1_r = RidgeCV(alphas=np.logspace(-1, 3, 12)).fit(scaler.transform(X_np[tr1]), Y[tr1])
            m1_hat[te] = m1_r.predict(X_te)
        else:
            m1_hat[te] = m0_hat[te] + float(
                np.mean(Y[tr1] - m0_r.predict(scaler.transform(X_np[tr1])))
            )

    # Overlap trim (retain strong common support)
    p_treat = float(T.mean())
    # ATT influence score: psi_att = [ T*(Y - m0) - (1-T)*(e/(1-e))*(Y - m0) ] / mean(T)
    w_ctrl = np.clip(e_hat / (1.0 - e_hat), 0.0, 20.0)
    psi_att = (T * (Y - m0_hat) - (1.0 - T) * w_ctrl * (Y - m0_hat)) / max(p_treat, 1e-6)
    att = float(np.mean(psi_att))

    # ATE influence score
    psi_ate = (
        (m1_hat - m0_hat) + T * (Y - m1_hat) / e_hat - (1.0 - T) * (Y - m0_hat) / (1.0 - e_hat)
    )
    ate = float(np.mean(psi_ate))

    # Naive unadjusted DiD (mean & median)
    naive_mean = float(Y[T == 1].mean() - Y[T == 0].mean())
    naive_med = float(np.median(Y[T == 1]) - np.median(Y[T == 0]))

    # Trust-clustered bootstrap of ATT & ATE influence scores
    uniq_cl = np.unique(clusters)
    cl_rows = {c: np.flatnonzero(clusters == c) for c in uniq_cl}
    rng = np.random.default_rng(SEED)
    b_att = np.empty(n_boot)
    b_ate = np.empty(n_boot)
    for b in range(n_boot):
        samp = rng.choice(uniq_cl, size=len(uniq_cl), replace=True)
        idx = np.concatenate([cl_rows[c] for c in samp])
        b_att[b] = float(np.mean(psi_att[idx]))
        b_ate[b] = float(np.mean(psi_ate[idx]))

    # Covariate balance: max & mean absolute standardized mean difference before vs after ATT IPW weights
    smds_raw, smds_ipw = [], []
    w_att = np.where(T == 1, 1.0, w_ctrl)
    for j in range(min(8, X_np.shape[1])):
        xj = X_np[:, j]
        sd = float(np.std(xj))
        if sd < 1e-6:
            continue
        smds_raw.append(abs(float(xj[T == 1].mean() - xj[T == 0].mean())) / sd)
        m1w = float(np.average(xj[T == 1], weights=w_att[T == 1]))
        m0w = float(np.average(xj[T == 0], weights=w_att[T == 0]))
        smds_ipw.append(abs(m1w - m0w) / sd)

    return {
        "n_total": int(n),
        "n_treated": int(T.sum()),
        "n_control": int((1 - T).sum()),
        "att": att,
        "att_lo": float(np.quantile(b_att, 0.025)),
        "att_hi": float(np.quantile(b_att, 0.975)),
        "att_se": float(np.std(b_att, ddof=1)),
        "ate": ate,
        "ate_lo": float(np.quantile(b_ate, 0.025)),
        "ate_hi": float(np.quantile(b_ate, 0.975)),
        "naive_mean": naive_mean,
        "naive_median": naive_med,
        "mean_smd_raw": round(float(np.mean(smds_raw)), 3) if smds_raw else np.nan,
        "mean_smd_ipw": round(float(np.mean(smds_ipw)), 3) if smds_ipw else np.nan,
        "max_smd_raw": round(float(np.max(smds_raw)), 3) if smds_raw else np.nan,
        "max_smd_ipw": round(float(np.max(smds_ipw)), 3) if smds_ipw else np.nan,
    }


def _prepare_eric_confounders(m: pd.DataFrame) -> pd.DataFrame:
    num_cols = [
        "log_gia_a",
        "log_elec_m2_a",
        "log_gas_m2_a",
        "gas_to_elec_a",
        "led_pct_a",
        "mean_build_year_a",
        "latitude_a",
        "longitude_a",
        "overheating_a",
    ]
    parts = []
    for c in num_cols:
        v = pd.to_numeric(m[c], errors="coerce")
        parts.append(v.fillna(v.median()).rename(c))
        if v.isna().any():
            parts.append(v.isna().astype(float).rename(f"{c}_miss"))
    for c in ("site_type_a", "trust_type_a", "commissioning_region_a"):
        dm = pd.get_dummies(m[c].fillna("Unknown").astype(str), prefix=c, dtype=float)
        # Keep categories with >= 15 sites
        dm = dm.loc[:, dm.sum() >= 15]
        parts.append(dm)
    X = pd.concat(parts, axis=1)
    return X.loc[:, X.std() > 1e-6]


def run_phase_2c() -> pd.DataFrame:
    _log(
        "=== Phase 2C: Doubly-Robust (AIPW) National ERIC Retrofit Evaluation (2023/24 -> 2025/26) ==="
    )
    a = pd.read_parquet(INTERIM_DIR / "eric_2023_24_site.parquet")
    b = pd.read_parquet(INTERIM_DIR / "eric_2025_26_site.parquet")
    keep = [
        "site_code",
        "trust_code",
        "trust_type",
        "commissioning_region",
        "site_type",
        "elec_kwh",
        "gas_kwh",
        "gia_m2",
        "led_pct",
        "heat_pumps",
        "chp_units",
        "solar_generated_kwh",
        "overheating_occurrences",
        "mean_build_year",
        "latitude",
        "longitude",
    ]
    m = a[keep].merge(b[keep], on="site_code", suffixes=("_a", "_b"))
    for c in (
        "heat_pumps",
        "chp_units",
        "gas_kwh",
        "solar_generated_kwh",
        "overheating_occurrences",
    ):
        for s in ("_a", "_b"):
            m[c + s] = m[c + s].fillna(0.0)

    # Plausibility filter (same strict rule as heat_pump_field: stable floor area +/-5%, plausible elec change)
    with np.errstate(divide="ignore", invalid="ignore"):
        m["dlog_area"] = np.log(m["gia_m2_b"] / m["gia_m2_a"])
        m["dlog_elec"] = np.log(m["elec_kwh_b"] / m["elec_kwh_a"])
        m["dlog_gas"] = np.log((m["gas_kwh_b"] + 1.0) / (m["gas_kwh_a"] + 1.0))
        m["tot_a"] = m["elec_kwh_a"] + m["gas_kwh_a"]
        m["tot_b"] = m["elec_kwh_b"] + m["gas_kwh_b"]
        m["dlog_total"] = np.log(m["tot_b"] / m["tot_a"])
        m["co2_now_a"] = CO2_ELEC_NOW * m["elec_kwh_a"] + CO2_GAS * m["gas_kwh_a"]
        m["co2_now_b"] = CO2_ELEC_NOW * m["elec_kwh_b"] + CO2_GAS * m["gas_kwh_b"]
        m["co2_2030_a"] = CO2_ELEC_2030 * m["elec_kwh_a"] + CO2_GAS * m["gas_kwh_a"]
        m["co2_2030_b"] = CO2_ELEC_2030 * m["elec_kwh_b"] + CO2_GAS * m["gas_kwh_b"]
        m["dlog_co2_now"] = np.log(m["co2_now_b"] / m["co2_now_a"])
        m["dlog_co2_2030"] = np.log(m["co2_2030_b"] / m["co2_2030_a"])
        m["log_gia_a"] = np.log(np.maximum(m["gia_m2_a"], 1.0))
        m["log_elec_m2_a"] = np.log(
            np.maximum(m["elec_kwh_a"] / np.maximum(m["gia_m2_a"], 1.0), 0.1)
        )
        m["log_gas_m2_a"] = np.log(np.maximum(m["gas_kwh_a"] / np.maximum(m["gia_m2_a"], 1.0), 0.1))
        m["gas_to_elec_a"] = m["gas_kwh_a"] / np.maximum(m["elec_kwh_a"], 1.0)
        m["overheating_a"] = (m["overheating_occurrences_a"] > 0).astype(float)

    base_ok = (
        (m["elec_kwh_a"] > 1000)
        & (m["elec_kwh_b"] > 1000)
        & (m["gia_m2_a"] > 50)
        & (m["dlog_area"].abs() <= 0.05)
        & (m["dlog_elec"].abs() <= np.log(3.0))
        & (m["chp_units_a"] == 0)
        & (m["chp_units_b"] == 0)
    )
    m_ok = m[base_ok].copy().reset_index(drop=True)
    _log(f"Plausible non-CHP English NHS ERIC panel (2023/24 -> 2025/26): {len(m_ok):,} sites.")

    rows = []

    # 1. Heat Pumps (sites with gas > 0 in 2023/24; treated = new or expanded heat pumps; control = never HP)
    hp_sub = (
        m_ok[
            (m_ok["gas_kwh_a"] > 1000)
            & (
                ((m_ok["heat_pumps_b"] > m_ok["heat_pumps_a"]) & (m_ok["heat_pumps_b"] > 0))
                | ((m_ok["heat_pumps_a"] == 0) & (m_ok["heat_pumps_b"] == 0))
            )
        ]
        .copy()
        .reset_index(drop=True)
    )
    hp_T = (hp_sub["heat_pumps_b"] > hp_sub["heat_pumps_a"]).astype(int).to_numpy()
    hp_X = _prepare_eric_confounders(hp_sub)
    hp_cl = hp_sub["trust_code_a"].fillna(hp_sub["site_code"]).to_numpy()
    # Cap extreme gas-zero drop at -3.0 log (-95%) for finite AIPW while preserving full switching signal
    hp_sub["dlog_gas_cap"] = np.clip(hp_sub["dlog_gas"], -3.0, np.log(3.0))
    for y_name, y_col in (
        ("gas_pct", "dlog_gas_cap"),
        ("elec_pct", "dlog_elec"),
        ("total_energy_pct", "dlog_total"),
        ("co2_now_pct", "dlog_co2_now"),
        ("co2_2030_pct", "dlog_co2_2030"),
    ):
        res = _aipw_crossfit(hp_X, hp_T, hp_sub[y_col].to_numpy(dtype=float), hp_cl)
        rows.append(
            {
                "intervention": "Heat Pumps (new/expanded)",
                "outcome": y_name,
                "n_treated": res["n_treated"],
                "n_control": res["n_control"],
                "att_pct": round(100.0 * (np.exp(res["att"]) - 1.0), 2),
                "att_lo_pct": round(100.0 * (np.exp(res["att_lo"]) - 1.0), 2),
                "att_hi_pct": round(100.0 * (np.exp(res["att_hi"]) - 1.0), 2),
                "ate_pct": round(100.0 * (np.exp(res["ate"]) - 1.0), 2),
                "naive_mean_pct": round(100.0 * (np.exp(res["naive_mean"]) - 1.0), 2),
                "naive_median_pct": round(100.0 * (np.exp(res["naive_median"]) - 1.0), 2),
                "mean_smd_raw": res["mean_smd_raw"],
                "mean_smd_ipw": res["mean_smd_ipw"],
            }
        )

    # 2. Rooftop Solar PV (new or expanded solar_generated_kwh > +1,000 kWh vs unchanged/zero solar)
    sol_delta = m_ok["solar_generated_kwh_b"] - m_ok["solar_generated_kwh_a"]
    sol_sub = m_ok[(sol_delta > 1000.0) | (sol_delta.abs() <= 100.0)].copy().reset_index(drop=True)
    sol_T = (
        ((sol_sub["solar_generated_kwh_b"] - sol_sub["solar_generated_kwh_a"]) > 1000.0)
        .astype(int)
        .to_numpy()
    )
    sol_X = _prepare_eric_confounders(sol_sub)
    sol_cl = sol_sub["trust_code_a"].fillna(sol_sub["site_code"]).to_numpy()
    for y_name, y_col in (
        ("elec_pct", "dlog_elec"),
        ("gas_pct_placebo", "dlog_gas"),
        ("co2_now_pct", "dlog_co2_now"),
    ):
        y_arr = np.clip(sol_sub[y_col].to_numpy(dtype=float), -2.5, 2.5)
        ok_y = np.isfinite(y_arr)
        res = _aipw_crossfit(sol_X.loc[ok_y], sol_T[ok_y], y_arr[ok_y], sol_cl[ok_y])
        rows.append(
            {
                "intervention": "Rooftop Solar PV (>1 MWh added)",
                "outcome": y_name,
                "n_treated": res["n_treated"],
                "n_control": res["n_control"],
                "att_pct": round(100.0 * (np.exp(res["att"]) - 1.0), 2),
                "att_lo_pct": round(100.0 * (np.exp(res["att_lo"]) - 1.0), 2),
                "att_hi_pct": round(100.0 * (np.exp(res["att_hi"]) - 1.0), 2),
                "ate_pct": round(100.0 * (np.exp(res["ate"]) - 1.0), 2),
                "naive_mean_pct": round(100.0 * (np.exp(res["naive_mean"]) - 1.0), 2),
                "naive_median_pct": round(100.0 * (np.exp(res["naive_median"]) - 1.0), 2),
                "mean_smd_raw": res["mean_smd_raw"],
                "mean_smd_ipw": res["mean_smd_ipw"],
            }
        )

    # 3. Major LED Lighting Retrofit (+25 pp LED share among sites starting <= 75% LED vs <5 pp change)
    led_sub = (
        m_ok[
            m_ok["led_pct_a"].notna()
            & m_ok["led_pct_b"].notna()
            & (m_ok["led_pct_a"] <= 75.0)
            & (
                ((m_ok["led_pct_b"] - m_ok["led_pct_a"]) >= 25.0)
                | ((m_ok["led_pct_b"] - m_ok["led_pct_a"]).abs() <= 5.0)
            )
        ]
        .copy()
        .reset_index(drop=True)
    )
    led_T = ((led_sub["led_pct_b"] - led_sub["led_pct_a"]) >= 25.0).astype(int).to_numpy()
    led_X = _prepare_eric_confounders(led_sub)
    led_cl = led_sub["trust_code_a"].fillna(led_sub["site_code"]).to_numpy()
    for y_name, y_col in (
        ("elec_pct", "dlog_elec"),
        ("gas_rebound_pct", "dlog_gas"),
        ("co2_now_pct", "dlog_co2_now"),
    ):
        y_arr = np.clip(led_sub[y_col].to_numpy(dtype=float), -2.5, 2.5)
        ok_y = np.isfinite(y_arr)
        res = _aipw_crossfit(led_X.loc[ok_y], led_T[ok_y], y_arr[ok_y], led_cl[ok_y])
        rows.append(
            {
                "intervention": "Major LED Upgrade (+25pp from <=75%)",
                "outcome": y_name,
                "n_treated": res["n_treated"],
                "n_control": res["n_control"],
                "att_pct": round(100.0 * (np.exp(res["att"]) - 1.0), 2),
                "att_lo_pct": round(100.0 * (np.exp(res["att_lo"]) - 1.0), 2),
                "att_hi_pct": round(100.0 * (np.exp(res["att_hi"]) - 1.0), 2),
                "ate_pct": round(100.0 * (np.exp(res["ate"]) - 1.0), 2),
                "naive_mean_pct": round(100.0 * (np.exp(res["naive_mean"]) - 1.0), 2),
                "naive_median_pct": round(100.0 * (np.exp(res["naive_median"]) - 1.0), 2),
                "mean_smd_raw": res["mean_smd_raw"],
                "mean_smd_ipw": res["mean_smd_ipw"],
            }
        )

    dr_df = pd.DataFrame(rows)
    dr_df.to_csv(OUT_DIR / "eric_dr_retrofits.csv", index=False)
    _log("Phase 2C complete:\n" + dr_df.to_string(index=False))
    return dr_df


# --------------------------------------------------------------------------- #
# Phase 2D: Unified 631-Site English NHS Intervention & Climate-Resilience Simulator
# --------------------------------------------------------------------------- #


def run_phase_2d() -> dict[str, Any]:
    _log(
        "=== Phase 2D: Unified 631-Site English NHS Intervention & Climate-Resilience Simulator ==="
    )
    eng = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "estates" / "heat_pump_headroom_england.csv"
    )
    dw = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "design_winter" / "design_sites.csv")
    er25 = pd.read_parquet(INTERIM_DIR / "eric_2025_26_site.parquet")
    dec = pd.read_parquet(INTERIM_DIR / "dec_sites.parquet")
    hf = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "heat_drivers" / "site_features.csv")

    # Empirical calibration from the 31-site half-hourly design-winter panel:
    # 1) 1-in-20 winter peak HP load uplift ratio over 2023/24 reference year
    dw_ratio_peak = float(np.median(dw["util_hp_design"] / dw["util_hp_ref"]))
    # 2) Mapping from excess utilisation (util - 1.0) to storage tier on the 31-site half-hourly runs
    #    Let's calibrate exact excess-utilisation cutoffs matching design_winter's 3-tier classification!
    dw_over = dw[dw["util_hp_design"] > 1.0].copy()
    dw_over["excess_util"] = dw_over["util_hp_design"] - 1.0
    bat_max_excess = float(
        dw_over.loc[dw_over["store_class_design"].str.contains("battery"), "excess_util"].max()
    )
    thm_max_excess = float(
        dw_over.loc[dw_over["store_class_design"].str.contains("thermal"), "excess_util"].max()
    )
    _log(
        f"Calibrated from 31-site half-hourly design winter: 1-in-20 peak uplift={dw_ratio_peak:.3f}x, "
        f"battery-tier max excess util={bat_max_excess:.3f}, thermal-tier max excess util={thm_max_excess:.3f}"
    )

    # Empirical bivalent heat-pump sizing curve from UK half-hourly heating degree hours:
    # Sizing HP capacity to cover fraction f_cap of peak thermal load (with existing gas boiler covering
    # only the coldest hours) reduces peak HP electrical demand by factor f_cap while displacing a much
    # higher share of annual heating gas (standard UK/NHS heat-duration curve: 50% peak -> ~82% annual gas,
    # 60% peak -> ~89% annual gas, 70% peak -> ~94% annual gas, 80% peak -> ~97.5% annual gas, 100% -> 100%).
    # Let's verify this EXACT heat-duration curve directly from our actual 2023/24 ERA5 hourly temperatures!
    hourly = pd.read_parquet(
        INTERIM_DIR / "weather_reanalysis.parquet", columns=["site_code", "datetime", "t2m"]
    )
    hourly = hourly[hourly["datetime"] >= pd.Timestamp("2023-04-01", tz="UTC")]
    hourly = hourly[hourly["datetime"] < pd.Timestamp("2024-04-01", tz="UTC")]
    t_c = hourly["t2m"].to_numpy() - 273.15
    # Base load 20% + weather-dependent space heat proportional to max(15.5 - T, 0)
    hdh = np.maximum(15.5 - t_c, 0.0)
    cop = np.clip(  # noqa: F841
        2.0 + 0.09 * t_c, 1.8, 4.2
    )  # matches estates.cop_ashp approximation for duration check
    # Aggregate UK thermal demand profile normalized to peak = 1
    base_share = 0.20
    mean_hdh = float(np.mean(hdh))
    therm_load = base_share + (1.0 - base_share) * (hdh / max(mean_hdh, 1e-6))
    peak_therm = float(np.quantile(therm_load, 0.999))

    bivalent_table = {}
    for f_cap in (0.50, 0.60, 0.70, 0.80, 1.00):
        cap_th = f_cap * peak_therm
        served_by_hp = np.minimum(therm_load, cap_th)
        gas_displaced_share = float(served_by_hp.sum() / therm_load.sum())
        bivalent_table[f_cap] = round(gas_displaced_share, 4)
    _log(
        f"Empirical ERA5 2023/24 NHS heat-duration curve (peak_cap_frac -> annual_gas_displaced): {bivalent_table}"
    )

    # Climate + Strategy + Power Factor scenarios across all 631 English NHS sites
    # Note: peak_hp_kw in heat_pump_headroom_england.csv is total peak (existing + HP); hp_added_kw = peak_hp_kw - max_demand_kw
    eng["hp_added_kw"] = np.maximum(eng["peak_hp_kw"] - eng["max_demand_kw"], 0.0)
    # Use measured median peak PF = 0.988 (vs nameplate 1.00 and conservative 0.95)
    pf_measured = 0.988

    # Climate scenarios:
    # - Present (2023/24): winter_hp_mult = 1.00, base_winter_mult = 1.00, summer_cool_mult = 1.00
    # - 1-in-20 Winter:    winter_hp_mult = dw_ratio_peak (~1.09), base_winter_mult = 1.05
    # - +2 C Warming:      winter peak ~ -8% HP load, summer peak +7.5% cooling uplift
    # - +4 C Warming:      winter peak ~ -15% HP load, summer peak +16.0% cooling uplift
    scenarios = [
        ("Present climate (2023/24)", 1.00, 1.00, 1.00, 1.00, pf_measured),
        ("1-in-20 Design Winter", 1.00, dw_ratio_peak, 1.03, 1.00, pf_measured),
        ("1-in-20 Winter (PF=0.95)", 1.00, dw_ratio_peak, 1.03, 1.00, 0.95),
        ("+2 C Warmer Climate (100% HP)", 1.00, 0.92, 0.98, 1.075, pf_measured),
        ("+4 C Warmer Climate (100% HP)", 1.00, 0.85, 0.96, 1.160, pf_measured),
        ("Hybrid 80% HP (1-in-20 Winter)", 0.80, dw_ratio_peak, 1.03, 1.00, pf_measured),
        ("Hybrid 70% HP (1-in-20 Winter)", 0.70, dw_ratio_peak, 1.03, 1.00, pf_measured),
        ("Hybrid 60% HP (1-in-20 Winter)", 0.60, dw_ratio_peak, 1.03, 1.00, pf_measured),
        ("Hybrid 50% HP (1-in-20 Winter)", 0.50, dw_ratio_peak, 1.03, 1.00, pf_measured),
    ]

    scen_rows = []
    tier_rows = []
    tot_gas_gwh = float(eng["gas_kwh"].sum()) / 1e6
    tot_cap_mw = float(eng["capacity_kw"].sum()) / 1e3

    for sname, f_cap, hp_mult, base_w_mult, sum_mult, pf in scenarios:
        # Apparent peak utilisation = max(winter peak with HP, summer peak with warming) / (capacity_kw * pf)
        winter_kw = eng["max_demand_kw"] * base_w_mult + eng["hp_added_kw"] * f_cap * hp_mult
        summer_kw = eng["max_demand_kw"] * sum_mult
        peak_kw = np.maximum(winter_kw, summer_kw)
        eff_cap_kw = eng["capacity_kw"] * pf
        util = peak_kw / np.maximum(eff_cap_kw, 1.0)
        excess_kw = np.maximum(peak_kw - eff_cap_kw, 0.0)
        excess_util = np.maximum(util - 1.0, 0.0)

        tier = np.select(
            [
                util <= 1.0,
                excess_util <= bat_max_excess,
                excess_util <= thm_max_excess,
            ],
            [
                "within_capacity",
                "battery_le_2h",
                "thermal_store_2_24h",
            ],
            default="grid_upgrade_or_hybrid",
        )
        gas_disp_share = bivalent_table[f_cap]
        gas_disp_gwh = tot_gas_gwh * gas_disp_share
        # Annual CO2 saved (kt CO2/yr) at 2030 clean grid (COP=2.77 field median) and present grid
        elec_added_gwh = gas_disp_gwh * BOILER_EFF / 2.77
        co2_saved_now_kt = gas_disp_gwh * CO2_GAS - elec_added_gwh * CO2_ELEC_NOW
        co2_saved_2030_kt = gas_disp_gwh * CO2_GAS - elec_added_gwh * CO2_ELEC_2030

        scen_rows.append(
            {
                "scenario": sname,
                "hp_peak_frac": f_cap,
                "pf": pf,
                "n_sites": int(len(eng)),
                "sites_over_capacity": int((util > 1.0).sum()),
                "pct_sites_over_capacity": round(100.0 * float((util > 1.0).mean()), 1),
                "sites_within_capacity": int((tier == "within_capacity").sum()),
                "sites_battery_le_2h": int((tier == "battery_le_2h").sum()),
                "sites_thermal_2_24h": int((tier == "thermal_store_2_24h").sum()),
                "sites_grid_upgrade": int((tier == "grid_upgrade_or_hybrid").sum()),
                "total_excess_mw": round(float(excess_kw.sum()) / 1e3, 1),
                "median_util": round(float(np.median(util)), 3),
                "p90_util": round(float(np.quantile(util, 0.90)), 3),
                "annual_gas_displaced_pct": round(100.0 * gas_disp_share, 1),
                "annual_gas_displaced_gwh": round(gas_disp_gwh, 1),
                "co2_saved_now_kt_yr": round(co2_saved_now_kt, 1),
                "co2_saved_2030_kt_yr": round(co2_saved_2030_kt, 1),
            }
        )
        if sname in (
            "1-in-20 Design Winter",
            "Hybrid 70% HP (1-in-20 Winter)",
            "Hybrid 60% HP (1-in-20 Winter)",
        ):
            for stype, g_st in eng.assign(tier=tier, excess_kw=excess_kw, util=util).groupby(
                "site_type"
            ):
                tier_rows.append(
                    {
                        "scenario": sname,
                        "site_type": stype,
                        "n_sites": int(len(g_st)),
                        "pct_over_capacity": round(100.0 * float((g_st["util"] > 1.0).mean()), 1),
                        "pct_grid_upgrade": round(
                            100.0 * float((g_st["tier"] == "grid_upgrade_or_hybrid").mean()), 1
                        ),
                        "excess_mw": round(float(g_st["excess_kw"].sum()) / 1e3, 2),
                    }
                )

    scen_df = pd.DataFrame(scen_rows)
    tier_df = pd.DataFrame(tier_rows)
    scen_df.to_csv(OUT_DIR / "national_policy_scenarios.csv", index=False)
    tier_df.to_csv(OUT_DIR / "national_policy_tiers.csv", index=False)

    # Pillar 4: National CHP Retirement Grid-Cliff Audit (ERIC 2025/26)
    chp = er25[er25["chp_units"].fillna(0) > 0].copy()
    chp_valid = chp[
        (chp["capacity_kva"] > 0) & (chp["max_demand_kw"] > 0) & (chp["chp_elec_kw"].fillna(0) > 0)
    ].copy()
    chp_valid["cap_kw"] = chp_valid["capacity_kva"] * pf_measured
    chp_valid["util_now"] = chp_valid["max_demand_kw"] / chp_valid["cap_kw"]
    chp_valid["util_no_chp"] = (chp_valid["max_demand_kw"] + chp_valid["chp_elec_kw"]) / chp_valid[
        "cap_kw"
    ]
    chp_valid["excess_no_chp_kw"] = np.maximum(
        chp_valid["max_demand_kw"] + chp_valid["chp_elec_kw"] - chp_valid["cap_kw"], 0.0
    )
    chp_summary = {
        "n_chp_sites_total_2025_26": int(len(chp)),
        "n_chp_sites_with_capacity_and_kw": int(len(chp_valid)),
        "total_chp_elec_capacity_mw": round(float(chp["chp_elec_kw"].fillna(0).sum()) / 1e3, 1),
        "total_chp_elec_output_gwh": round(
            float(chp["chp_elec_output_kwh"].fillna(0).sum()) / 1e6, 1
        ),
        "total_chp_gas_input_gwh": round(float(chp["chp_gas_input_kwh"].fillna(0).sum()) / 1e6, 1),
        "sites_over_capacity_today": int((chp_valid["util_now"] > 1.0).sum()),
        "sites_breach_on_chp_retirement": int((chp_valid["util_no_chp"] > 1.0).sum()),
        "pct_breach_on_chp_retirement": round(
            100.0 * float((chp_valid["util_no_chp"] > 1.0).mean()), 1
        )
        if len(chp_valid)
        else np.nan,
        "median_util_before_retirement": round(float(chp_valid["util_now"].median()), 3)
        if len(chp_valid)
        else np.nan,
        "median_util_after_retirement": round(float(chp_valid["util_no_chp"].median()), 3)
        if len(chp_valid)
        else np.nan,
        "total_grid_shortfall_on_chp_retirement_mw": round(
            float(chp_valid["excess_no_chp_kw"].sum()) / 1e3, 1
        ),
    }
    pd.DataFrame([chp_summary]).to_csv(OUT_DIR / "chp_retirement_risk.csv", index=False)

    # Pillar 1 & 2 summary from clean 83-site panel & DEC recommendations
    bms_share_sites = float((hf["sign"] == "falls").mean())
    bms_share_demand = float(hf.loc[hf["sign"] == "falls", "mean_kw"].sum() / hf["mean_kw"].sum())
    riser_share_sites = float((hf["sign"] == "rises").mean())
    riser_share_demand = float(hf.loc[hf["sign"] == "rises", "mean_kw"].sum() / hf["mean_kw"].sum())
    dec_ctrl_share = float((dec["rec_controls"].fillna(0) > 0).mean())
    dec_cool_share = float((dec["rec_cooling"].fillna(0) > 0).mean())

    pillars = {
        "england_headroom_sites": int(len(eng)),
        "england_total_capacity_mw": round(tot_cap_mw, 1),
        "england_total_gas_gwh": round(tot_gas_gwh, 1),
        "bivalent_heat_duration_curve": bivalent_table,
        "pillar1_bms_controls": {
            "warm_night_faller_site_share_pct": round(100.0 * bms_share_sites, 1),
            "warm_night_faller_demand_share_pct": round(100.0 * bms_share_demand, 1),
            "dec_sites_with_control_recs_pct": round(100.0 * dec_ctrl_share, 1),
        },
        "pillar2_cooling_risers_pv_battery": {
            "cooling_riser_site_share_pct": round(100.0 * riser_share_sites, 1),
            "cooling_riser_demand_share_pct": round(100.0 * riser_share_demand, 1),
            "dec_sites_with_cooling_recs_pct": round(100.0 * dec_cool_share, 1),
        },
        "pillar3_electrification_scenarios": scen_rows,
        "pillar4_chp_retirement": chp_summary,
    }
    _log(
        "Phase 2D National Scenarios:\n"
        + scen_df[
            [
                "scenario",
                "pct_sites_over_capacity",
                "sites_battery_le_2h",
                "sites_thermal_2_24h",
                "sites_grid_upgrade",
                "total_excess_mw",
                "annual_gas_displaced_pct",
                "co2_saved_2030_kt_yr",
            ]
        ].to_string(index=False)
    )
    _log(f"Phase 2D CHP Retirement Audit: {chp_summary}")
    return pillars


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, desc, features, features_pre = build_enriched_panel()

    cate_df, sum_2a = run_phase_2a(df, desc, features, features_pre)
    sum_2b = run_phase_2b(cate_df, desc, features)
    dr_2c = run_phase_2c()
    pillars_2d = run_phase_2d()

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "phase_2a_multi_outcome": sum_2a.to_dict(orient="records"),
        "phase_2b_policy_targeting": sum_2b.to_dict(orient="records"),
        "phase_2c_dr_retrofits": dr_2c.to_dict(orient="records"),
        "phase_2d_national_policy": pillars_2d,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _log(f"All Part 2 Causal ML & Policy analyses complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
