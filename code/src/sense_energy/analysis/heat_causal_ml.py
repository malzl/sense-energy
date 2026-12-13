"""Causal machine learning on the heat response: who responds, learned rather than tabulated.

The fixed-effect regressions gave each site its own heat slope and found that no descriptor
explains the spread. Here the question is put to orthogonal learners that search the covariate
space themselves:

1. **Residualisation.** Log demand (Y), the heat dose (T, degrees of daily mean above 20 degC)
   and the controls (cold dose, sunshine) are demeaned on specification B's fixed effects (site x
   year-month, site x weekday, date) by alternating projections; the controls are then partialled
   out of Y and T. What remains is within-site, within-month, within-day variation, as in the
   regressions.
2. **R-learner.** The conditional effect tau(x) minimises sum of T_res^2 (Y_res / T_res - tau(x))^2:
   a LightGBM regression of Y_res / T_res on x with weights T_res^2, cross-fitted over site folds
   so every site's effect is predicted by a model that never saw it.
3. **Causal forest** (econml ``CausalForestDML``) on the same residuals, with site-grouped
   cross-fitting, honest trees and per-site confidence intervals.
4. **Covariates x**: the site's estates and context descriptors (use, urban form, density, size,
   age, fuel, LED, intensity, peak W/m2, heat pumps, overheating, solar, tenure, load shape, the
   DEC cooling and heating fields) and three calendar modifiers of the day (weekend, bank
   holiday, school summer holiday); a second run adds the site's own diurnal signature (daytime
   sunshine slope, afternoon excess), which the regressions found to be the one thing that
   explains the spread.
5. **Checks**: the site-mean learned effect against the site's fixed-effect slope (correlation,
   calibration), the share of the slopes' true variance the learned effects recover, covariate
   importance, and a placebo with the site covariates shuffled across sites.

Outputs (``code/reports/heat_causal_ml/``): ``cate_site.csv``, ``importance.csv``,
``calendar_effects.csv``, ``summary.json``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from ..logging_utils import get_logger
from . import heat_drivers as hd
from . import weather_causal as wc
from . import weather_heterogeneity as wh

logger = get_logger(__name__)

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "heat_causal_ml"
FE = wc.SPECS["B"]["fe"]
CONTROLS = ["hdd14", "solar_kwh_m2"]
TREATMENT = "cdd20"
CALENDAR = ["is_weekend", "holiday", "school_summer"]
SITE_NUMERIC = [
    "log_density",
    "log_mean_kw",
    "mean_build_year",
    "gas_to_elec",
    "led_pct",
    "log_elec_per_m2",
    "peak_w_m2",
    "night_day_ratio",
    "weekend_ratio",
    "winter_summer_ratio",
    "summer_tmax",
    "dec_ac_share",
    "dec_cooled_share",
    "dec_electric_heating_share",
    "log_dec_elec_kwh_m2",
    "dec_operational_rating",
]
SITE_CATEGORICAL = [
    "use",
    "urban",
    "tenure_group",
    "heat_pumps_any",
    "overheats",
    "solar_eric",
    "dec_main_environment",
]
SIGNATURE = ["sun_day", "heat_afternoon_excess"]
N_FOLDS = 5
SEED = 20261108
MIN_ABS_T = 0.05  # residual dose below this carries no information on the slope


# --------------------------------------------------------------------------- #
# Residuals
# --------------------------------------------------------------------------- #


def demean_fe(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Alternating-projection demeaning of ``cols`` on the specification-B fixed effects."""
    from pyfixest.core.demean import demean

    flist = np.column_stack([pd.factorize(df[f])[0] for f in FE]).astype(np.uint64)
    x = df[cols].to_numpy(dtype=np.float64)
    out, ok = demean(x, flist, np.ones(len(df)), tol=1e-8)
    if not ok:
        logger.warning("demeaning did not converge")
    return pd.DataFrame(out, columns=cols, index=df.index)


def residualise(df: pd.DataFrame) -> pd.DataFrame:
    """Y and T net of the fixed effects and the controls (Frisch-Waugh-Lovell)."""
    cols = ["log_kw", TREATMENT, *CONTROLS]
    r = demean_fe(df, cols)
    w = r[CONTROLS].to_numpy()
    for c in ("log_kw", TREATMENT):
        beta, *_ = np.linalg.lstsq(w, r[c].to_numpy(), rcond=None)
        r[c] = r[c] - w @ beta
    return r.rename(columns={"log_kw": "y_res", TREATMENT: "t_res"})


def residualise_folds(df: pd.DataFrame, folds: dict[str, int]) -> pd.DataFrame:
    """Fold-honest FWL residualisation across site folds.

    Date fixed effects and control coefficients are estimated strictly on training-fold
    sites (``fold != k``) so held-out sites never leak into shared date shocks or control
    partial-out slopes. Held-out sites then subtract training date effects and demean only
    their own within-site month and weekday means.
    """
    cols = ["log_kw", TREATMENT, *CONTROLS]
    fold_arr = np.array([folds[s] for s in df["site_code"]])
    out = pd.DataFrame(np.nan, index=df.index, columns=["y_res", "t_res"])
    for k in sorted(set(fold_arr)):
        tr_mask = fold_arr != k
        te_mask = ~tr_mask
        tr_df = df.loc[tr_mask]
        te_df = df.loc[te_mask]

        # 1. Demean training fold on full Spec-B FEs and recover implied date effects.
        tr_dem = demean_fe(tr_df, cols)
        # Estimate date effect from training sites after removing training within-site month/dow means
        tr_within = tr_df[cols].copy()
        for fe_col in ("fe_month", "fe_dow"):
            tr_within = tr_within - tr_within.groupby(tr_df[fe_col]).transform("mean")
        date_eff = (tr_within - tr_dem).groupby(tr_df["date_id"]).mean()

        # 2. Apply training date effects to held-out sites, then demean within-site FEs only.
        te_adj = te_df[cols] - date_eff.reindex(te_df["date_id"]).fillna(0.0).to_numpy()
        for _ in range(6):
            for fe_col in ("fe_month", "fe_dow"):
                te_adj = te_adj - te_adj.groupby(te_df[fe_col]).transform("mean")

        # 3. Partial out controls using training-fold OLS slopes only.
        w_tr = tr_dem[CONTROLS].to_numpy()
        w_te = te_adj[CONTROLS].to_numpy()
        for src_col, dst_col in (("log_kw", "y_res"), (TREATMENT, "t_res")):
            beta, *_ = np.linalg.lstsq(w_tr, tr_dem[src_col].to_numpy(), rcond=None)
            if k == 0:
                # Ensure every row is populated out-of-fold via te_mask across all k
                pass
            out.loc[te_mask, dst_col] = te_adj[src_col].to_numpy() - w_te @ beta
    return out


def pre_period_signature(df: pd.DataFrame, split_date: str = "2025-01-01") -> pd.DataFrame:
    """Compute diurnal signature strictly on the pre-split discovery period to prevent
    circular same-sample outcome leakage into X."""
    pre = df[df["date"] < pd.Timestamp(split_date)].copy()
    terms_pre = hd.site_terms(pre)
    plain_pre = hd.plain_terms(pre)
    nd_pre = hd.night_day_terms(pre)
    blocks_pre = hd.block_slopes(pre)
    f_pre = hd.features(terms_pre, blocks_pre, plain_pre, nd_pre)
    return f_pre[SIGNATURE]


# --------------------------------------------------------------------------- #
# Covariates
# --------------------------------------------------------------------------- #


def site_covariates(desc: pd.DataFrame, features: pd.DataFrame, signature: bool) -> pd.DataFrame:
    """A numeric design per site: standardised numerics with missing indicators, one-hot
    categoricals; optionally the diurnal signature."""
    d = desc.copy()
    if signature:
        for c in SIGNATURE:
            d[c] = features[c].reindex(d.index)
    numeric = SITE_NUMERIC + (SIGNATURE if signature else [])
    parts = []
    for c in numeric:
        v = pd.to_numeric(d[c], errors="coerce")
        z = (v - v.mean()) / v.std() if v.std() > 0 else v * 0
        parts.append(z.fillna(0).rename(c))
        if v.isna().any():
            parts.append(v.isna().astype(float).rename(f"{c}__missing"))
    for c in SITE_CATEGORICAL:
        dm = pd.get_dummies(d[c].astype("string"), prefix=c, dtype=float)
        parts.append(dm)
    x = pd.concat(parts, axis=1)
    x = x.loc[:, x.std() > 0]
    x.columns = safe_names(list(x.columns))
    return x


def safe_names(names: list[str]) -> list[str]:
    """LightGBM-safe, unique column names (letters, digits and underscores only)."""
    import re

    out, seen = [], set()
    for n in names:
        base = re.sub(r"[^0-9A-Za-z_]+", "_", str(n)).strip("_") or "x"
        name, k = base, 1
        while name in seen:
            k += 1
            name = f"{base}_{k}"
        seen.add(name)
        out.append(name)
    return out


def design(df: pd.DataFrame, x_site: pd.DataFrame) -> pd.DataFrame:
    """Site covariates broadcast to site-days plus the calendar modifiers."""
    x = x_site.reindex(df["site_code"]).to_numpy()
    out = pd.DataFrame(x, columns=x_site.columns, index=df.index)
    out["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(float).to_numpy()
    out["holiday"] = df["holiday"].to_numpy(dtype=float)
    out["school_summer"] = df["school_summer"].to_numpy(dtype=float)
    return out


# --------------------------------------------------------------------------- #
# Learners
# --------------------------------------------------------------------------- #


def site_folds(sites: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    u = np.array(sorted(set(sites)))
    rng.shuffle(u)
    return {s: i % n_folds for i, s in enumerate(u)}


def r_learner(
    x: pd.DataFrame, y_res: np.ndarray, t_res: np.ndarray, sites: np.ndarray
) -> np.ndarray:
    """Cross-fitted R-learner with LightGBM: tau(x) for every row, predicted out of fold."""
    import lightgbm as lgb

    folds = site_folds(sites)
    fold = np.array([folds[s] for s in sites])
    keep = np.abs(t_res) > MIN_ABS_T
    target = np.where(keep, y_res / np.where(keep, t_res, 1.0), 0.0)
    weight = np.where(keep, t_res**2, 0.0)
    tau = np.full(len(x), np.nan)
    params = dict(
        objective="regression",
        learning_rate=0.03,
        n_estimators=600,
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
        m.fit(x[tr], target[tr], sample_weight=weight[tr])
        tau[fold == k] = m.predict(x[fold == k])
    return tau


def causal_forest(
    x: pd.DataFrame,
    y_res: np.ndarray,
    t_res: np.ndarray,
    sites: np.ndarray,
    n_estimators: int = 600,
    seed: int = SEED,
):
    """econml CausalForestDML on a training site set, site-grouped nuisance cross-fitting."""
    import warnings

    from econml.dml import CausalForestDML
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold

    warnings.simplefilter("ignore", ConvergenceWarning)
    n_splits = min(N_FOLDS, len(np.unique(sites)))
    min_leaf = min(200, max(10, int(0.02 * len(y_res))))
    est = CausalForestDML(
        model_y=RidgeCV(alphas=np.logspace(-2, 3, 12)),
        model_t=RidgeCV(alphas=np.logspace(-2, 3, 12)),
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


def oof_causal_forest(
    x: pd.DataFrame,
    y_res: np.ndarray,
    t_res: np.ndarray,
    sites: np.ndarray,
    n_boot: int = 16,
    trees_per_boot: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, list]:
    """True out-of-fold CausalForestDML over site clusters with site-cluster bootstrap CIs.

    ``CausalForestDML(cv=GroupKFold)`` only cross-fits its first-stage nuisance models;
    evaluating ``est.effect(X)`` on the training panel leaks site identities across daily
    rows. Here each fold's causal forest ensemble never sees any observation from the
    held-out sites, and confidence intervals come from resampling whole training-site
    clusters rather than treating daily rows within a site as independent.
    """
    folds = site_folds(sites)
    fold = np.array([folds[s] for s in sites])
    tau = np.full(len(x), np.nan)
    lo = np.full(len(x), np.nan)
    hi = np.full(len(x), np.nan)
    imp_accum = np.zeros(x.shape[1], dtype=float)
    fold_models = []
    x_np = x.to_numpy()

    for k in range(N_FOLDS):
        tr = fold != k
        te = ~tr
        tr_sites = np.unique(sites[tr])
        site_to_rows = {s: np.flatnonzero(tr & (sites == s)) for s in tr_sites}
        rng = np.random.default_rng(SEED + 100 * k)

        # Full training-fold forest for point prediction & feature importances
        est_full = causal_forest(
            x.iloc[tr], y_res[tr], t_res[tr], sites[tr], n_estimators=400, seed=SEED + k
        )
        tau[te] = est_full.effect(x_np[te])
        imp_accum += est_full.feature_importances_ / N_FOLDS
        fold_models.append((te, est_full))

        # Site-cluster bootstrap replicates for cluster-honest out-of-fold uncertainty
        boot_preds = np.empty((n_boot, int(te.sum())), dtype=float)
        for b in range(n_boot):
            sampled = rng.choice(tr_sites, size=len(tr_sites), replace=True)
            # Assign distinct group IDs per bootstrap draw so GroupKFold stays balanced
            idx_list, grp_list = [], []
            for draw_i, s_code in enumerate(sampled):
                r_idx = site_to_rows[s_code]
                idx_list.append(r_idx)
                grp_list.append(np.full(len(r_idx), f"{s_code}__{draw_i}", dtype=object))
            b_idx = np.concatenate(idx_list)
            b_grp = np.concatenate(grp_list)
            est_b = causal_forest(
                x.iloc[b_idx],
                y_res[b_idx],
                t_res[b_idx],
                b_grp,
                n_estimators=trees_per_boot,
                seed=SEED + 1000 * k + b,
            )
            boot_preds[b] = est_b.effect(x_np[te])

        se_te = np.std(boot_preds, axis=0, ddof=1)
        lo[te] = tau[te] - 1.96 * se_te
        hi[te] = tau[te] + 1.96 * se_te

    imp = pd.Series(imp_accum, index=x.columns).sort_values(ascending=False)
    return tau, lo, hi, imp, fold_models


def importance(x: pd.DataFrame, est) -> pd.Series:
    return pd.Series(est.feature_importances_, index=x.columns).sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def site_summary(df: pd.DataFrame, tau: np.ndarray, label: str) -> pd.DataFrame:
    return pd.Series(tau, index=df.index).groupby(df["site_code"]).mean().rename(label).to_frame()


def agreement(cate: pd.Series, slope: pd.Series, se: pd.Series) -> dict:
    """Correlation, calibration, raw uncalibrated DerSimonian-Laird R2, and post-hoc slope-adjusted
    variance share against fixed-effect site slopes."""
    d = pd.concat([cate.rename("cate"), slope.rename("slope"), se.rename("se")], axis=1).dropna()
    d = d[d["se"] > 0]
    corr = float(d[["cate", "slope"]].corr().iloc[0, 1])
    b = np.polyfit(d["cate"], d["slope"], 1)
    tau2 = wh.random_effects(d["slope"], d["se"])["tau"] ** 2
    raw_resid = d["slope"] - d["cate"]
    tau2_raw = wh.random_effects(raw_resid, d["se"])["tau"] ** 2
    resid = d["slope"] - (b[0] * d["cate"] + b[1])
    tau2_resid = wh.random_effects(resid, d["se"])["tau"] ** 2
    meta_r2 = hd.meta_regression(
        d["slope"].to_numpy(), d["se"].to_numpy(), d["cate"].to_numpy()[:, None]
    )["r2_true"]
    return {
        "sites": int(len(d)),
        "corr": round(corr, 3),
        "calibration_slope": round(float(b[0]), 3),
        "sd_cate_pct": round(100 * float(d["cate"].std()), 2),
        "sd_true_slope_pct": round(100 * float(np.sqrt(tau2)), 2),
        "raw_uncalibrated_variance_recovered": round(1 - tau2_raw / tau2, 3)
        if tau2 > 0
        else np.nan,
        "wls_meta_variance_recovered": round(float(meta_r2), 3) if np.isfinite(meta_r2) else np.nan,
        "share_true_variance_recovered": (
            round(max(0.0, 1 - tau2_resid / tau2), 3) if (tau2 > 0 and corr > 0) else 0.0
        ),
    }


def calendar_effects_oof(x: pd.DataFrame, fold_models: list) -> pd.DataFrame:
    """Out-of-fold average effect with each calendar modifier switched on and off."""
    rows = []
    for c in CALENDAR:
        for v in (0.0, 1.0):
            xx = x.copy()
            xx[c] = v
            xx_np = xx.to_numpy()
            eff = np.full(len(x), np.nan)
            for te_mask, est_k in fold_models:
                eff[te_mask] = est_k.effect(xx_np[te_mask])
            rows.append({"modifier": c, "value": v, "effect_pct": 100 * float(np.nanmean(eff))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #


def run() -> dict:
    from threadpoolctl import threadpool_limits

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = hd.subset(wc.panel()).reset_index(drop=True)
    desc = hd.descriptors(df)
    features = pd.read_csv(hd.OUT_DIR / "site_features.csv").set_index("site_code")
    pre_sig = pre_period_signature(df, split_date="2025-01-01")
    features_clean = features.copy()
    for c in SIGNATURE:
        features_clean[c] = pre_sig[c].reindex(features_clean.index)

    # Post-2025 out-of-sample target slopes for temporal validation of pre-2025 signature
    post_terms = hd.site_terms(df[df["date"] >= pd.Timestamp("2025-01-01")].copy())
    post_heat = post_terms[post_terms["term"] == "cdd20"].set_index("site_code")

    sites = df["site_code"].to_numpy()
    folds = site_folds(sites)
    res = residualise_folds(df, folds)
    y_res, t_res = res["y_res"].to_numpy(), res["t_res"].to_numpy()
    slope, se = features["heat"], features["heat_se"]

    out, summary = (
        {},
        {
            "sites": int(df["site_code"].nunique()),
            "rows": int(len(df)),
            "protocol": "outer 5-fold site-grouped cross-fitting with fold-honest FWL residualisation, pre-2025 diurnal signature, and site-cluster bootstrap CIs",
        },
    )
    with threadpool_limits(8):
        for label, signature in (("observables", False), ("observables + signature", True)):
            x_site = site_covariates(desc, features_clean, signature)
            x = design(df, x_site)
            tau_r = r_learner(x, y_res, t_res, sites)
            tau_f, lo, hi, imp, fold_models = oof_causal_forest(
                x, y_res, t_res, sites, n_boot=12, trees_per_boot=40
            )
            s = site_summary(df, tau_r, "tau_rlearner").join(site_summary(df, tau_f, "tau_forest"))
            s = s.join(site_summary(df, lo, "tau_forest_lo")).join(
                site_summary(df, hi, "tau_forest_hi")
            )
            s["slope_fe"], s["slope_fe_se"] = slope.reindex(s.index), se.reindex(s.index)
            s["set"] = label
            out[label] = s
            imp.rename("importance").rename_axis("covariate").reset_index().assign(
                set=label
            ).to_csv(
                OUT_DIR / f"importance_{'signature' if signature else 'observables'}.csv",
                index=False,
            )
            # Placebo: site covariates shuffled across sites, evaluated on BOTH R-learner and OOF forest.
            rng = np.random.default_rng(SEED)
            perm = x_site.copy()
            perm[:] = x_site.to_numpy()[rng.permutation(len(x_site))]
            x_perm = design(df, perm)
            tau_p_r = r_learner(x_perm, y_res, t_res, sites)
            tau_p_f, *_ = oof_causal_forest(
                x_perm, y_res, t_res, sites, n_boot=4, trees_per_boot=40
            )
            sp_r = site_summary(df, tau_p_r, "tau_placebo_r")
            sp_f = site_summary(df, tau_p_f, "tau_placebo_f")

            # Check CI coverage against Driscoll-Kraay FE slopes
            valid_ci = s.dropna(subset=["tau_forest_lo", "tau_forest_hi", "slope_fe"])
            ci_cov = float(
                (
                    (valid_ci["slope_fe"] >= valid_ci["tau_forest_lo"])
                    & (valid_ci["slope_fe"] <= valid_ci["tau_forest_hi"])
                ).mean()
            )
            entry = {
                "r_learner": agreement(s["tau_rlearner"], slope, se),
                "forest": agreement(s["tau_forest"], slope, se),
                "placebo_r_learner": agreement(sp_r["tau_placebo_r"], slope, se),
                "placebo_forest": agreement(sp_f["tau_placebo_f"], slope, se),
                "forest_ci_covers_fe_slope_pct": round(100 * ci_cov, 1),
                "forest_top_covariates": imp.head(8).round(3).to_dict(),
                "forest_mean_effect_pct": round(100 * float(np.nanmean(tau_f)), 2),
                "calendar": calendar_effects_oof(x, fold_models).to_dict("records"),
                "sites_significant_positive": int((s["tau_forest_lo"] > 0).sum()),
                "sites_significant_negative": int((s["tau_forest_hi"] < 0).sum()),
            }
            if signature and not post_heat.empty:
                entry["forest_vs_post2025_slopes"] = agreement(
                    s["tau_forest"], post_heat["slope"], post_heat["se"]
                )
            summary[label] = entry
            logger.info("%s: %s", label, json.dumps(summary[label])[:400])
    cate = pd.concat(out.values()).reset_index().rename(columns={"index": "site_code"})
    cate.to_csv(OUT_DIR / "cate_site.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    return {"cate": cate, "summary": summary}
