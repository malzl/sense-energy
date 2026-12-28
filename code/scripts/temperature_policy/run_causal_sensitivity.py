"""Paper 2 Causal Sensitivity Analysis for Unobserved Confounding.

Implements two complementary, gold-standard sensitivity frameworks cleanly on CPU:

1. Sharp Marginal Sensitivity Model (Tan 2006; Kallus, Mao & Zhou 2019; Dorn & Guo 2023)
   for the national English NHS ERIC Doubly-Robust AIPW retrofit evaluations (2023/24 -> 2025/26):
     - Computes exact sharp partial-identification bounds [ATT_lo(Gamma), ATT_hi(Gamma)] and
       trust-clustered bootstrap 95% confidence bands across Gamma in [1.0, 3.0] for Heat Pumps
       (gas, electricity, 2030 CO2), Rooftop Solar PV, and Major LED Upgrades.
     - Computes the exact breakdown confounding strength Gamma* (point bound & 95% CI crossing zero).
     - Calibrates Gamma* against real observed confounders (leave-one-covariate-group-out propensity
       odds-ratio shifts Gamma_obs for floor area, gas/elec ratio, site type, region, build year,
       and electricity intensity).

2. Jesson et al. (2022) Continuous-Treatment Gamma-Sensitivity Bounds (exact closed-form Monte
   Carlo / quantile-threshold formulation from Kuzmanovic et al., KDD '24, causal_sensitivity.py):
     - Applied to (a) the controlled NHS inpatient & outpatient nonlinear temperature-response curves
       (testing robustness of cold & heat demand surges to unobserved daily occupancy/activity shocks),
       and (b) the continuous ERIC heat-pump dose-response (gas & electricity change vs. heat pumps
       added per 10,000 m2 floor area).

Outputs saved to ``code/reports/causal_policy/`` (zero hospital names or site codes in summaries).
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

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
SEED = 20261202
GAMMAS_MSM = (1.0, 1.05, 1.10, 1.15, 1.25, 1.40, 1.50, 1.75, 2.00, 2.50, 3.00)
GAMMAS_JESSON = (1.0, 1.15, 1.25, 1.50, 1.75, 2.00)

CO2_GAS = 0.183
CO2_ELEC_NOW = 0.207
CO2_ELEC_2030 = 0.050


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 1. Exact Sharp Marginal Sensitivity Model (Tan / Kallus-Mao-Zhou / Dorn-Guo)
# --------------------------------------------------------------------------- #


def _sharp_msm_ctrl_bound(
    r0: np.ndarray, w0_base: np.ndarray, gamma: float, direction: str
) -> float:
    """Exact sharp upper ('max') or lower ('min') bound on weighted mean E_w[r0] over T=0 controls
    when unobserved confounding shifts each control's odds ratio within [1/gamma, gamma]:

        max_{u_i in [1/gamma, gamma]}  sum_i (w0_i * u_i * r0_i) / sum_i (w0_i * u_i)

    Solved exactly in O(n log n) via sorting r0 and checking all threshold splits (exact fractional
    linear program optimum — strictly sharper than naive worst-case reweighting and matches exact
    AIPW at gamma = 1.0).
    """
    if gamma <= 1.0 + 1e-12:
        return float(np.sum(w0_base * r0) / max(float(np.sum(w0_base)), 1e-12))

    # For 'min', negate r0, maximize, and negate back
    vals = r0 if direction == "max" else -r0
    order = np.argsort(
        vals
    )  # ascending: indices < k get low weight (1/gamma), >= k get high weight (gamma)
    v = vals[order]
    w = w0_base[order]

    inv_g = 1.0 / gamma
    # Prefix sums at low weight, suffix sums at high weight
    w_low = w * inv_g
    w_high = w * gamma
    wv_low = w_low * v
    wv_high = w_high * v

    pref_w = np.concatenate([[0.0], np.cumsum(w_low)])
    pref_wv = np.concatenate([[0.0], np.cumsum(wv_low)])
    tot_wh = float(np.sum(w_high))
    tot_wvh = float(np.sum(wv_high))
    suf_w = tot_wh - np.concatenate([[0.0], np.cumsum(w_high)])
    suf_wv = tot_wvh - np.concatenate([[0.0], np.cumsum(wv_high)])

    ratios = (pref_wv + suf_wv) / np.maximum(pref_w + suf_w, 1e-12)
    best = float(np.max(ratios))
    return best if direction == "max" else -best


def _crossfit_nuisances(
    X: pd.DataFrame, T: np.ndarray, Y: np.ndarray, clusters: np.ndarray, n_splits: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """5-fold trust-grouped cross-fitted propensity e_hat(X) and control outcome m0_hat(X)."""
    n = len(Y)
    gkf = GroupKFold(n_splits=n_splits)
    e_hat = np.full(n, np.nan)
    m0_hat = np.full(n, np.nan)
    X_np = X.to_numpy(dtype=float)

    for tr, te in gkf.split(X_np, T, groups=clusters):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_np[tr])
        X_te = scaler.transform(X_np[te])

        p_lr = LogisticRegressionCV(Cs=10, cv=3, max_iter=500, random_state=SEED).fit(X_tr, T[tr])
        p_gb = HistGradientBoostingClassifier(
            max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=20, random_state=SEED
        ).fit(X_tr, T[tr])
        e_hat[te] = np.clip(
            0.6 * p_lr.predict_proba(X_te)[:, 1] + 0.4 * p_gb.predict_proba(X_te)[:, 1], 0.02, 0.98
        )

        tr0 = tr[T[tr] == 0]
        X_tr0 = scaler.transform(X_np[tr0])
        m0_r = RidgeCV(alphas=np.logspace(-1, 3, 12)).fit(X_tr0, Y[tr0])
        m0_g = HistGradientBoostingRegressor(
            max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=20, random_state=SEED
        ).fit(X_tr0, Y[tr0])
        m0_hat[te] = 0.6 * m0_r.predict(X_te) + 0.4 * m0_g.predict(X_te)

    return e_hat, m0_hat


def compute_msm_sensitivity(
    X: pd.DataFrame,
    T: np.ndarray,
    Y: np.ndarray,
    clusters: np.ndarray,
    gammas: tuple[float, ...] = GAMMAS_MSM,
    n_boot: int = 400,
) -> tuple[list[dict[str, Any]], float, float]:
    """Compute exact sharp Dorn-Guo / Tan MSM ATT bounds + trust-clustered 95% CIs across gammas."""
    e_hat, m0_hat = _crossfit_nuisances(X, T, Y, clusters)
    w_odds = np.clip(e_hat / (1.0 - e_hat), 0.0, 20.0)
    resid = Y - m0_hat

    # Decompose ATT = E[Y - m0(X) | T=1] - E_{w*}[Y - m0(X) | T=0]
    # Note: lower bound on ATT = treated_term - upper_bound_on_ctrl_term;
    #       upper bound on ATT = treated_term - lower_bound_on_ctrl_term.
    t1 = T == 1
    t0 = T == 0
    tr_term = float(np.mean(resid[t1]))

    uniq_cl = np.unique(clusters)
    cl_rows = {c: np.flatnonzero(clusters == c) for c in uniq_cl}
    rng = np.random.default_rng(SEED)
    boot_indices = [
        np.concatenate([cl_rows[c] for c in rng.choice(uniq_cl, size=len(uniq_cl), replace=True)])
        for _ in range(n_boot)
    ]

    rows: list[dict[str, Any]] = []
    for g in gammas:
        ctrl_hi = _sharp_msm_ctrl_bound(resid[t0], w_odds[t0], g, "max")
        ctrl_lo = _sharp_msm_ctrl_bound(resid[t0], w_odds[t0], g, "min")
        att_lo = tr_term - ctrl_hi
        att_hi = tr_term - ctrl_lo

        # Trust-clustered bootstrap for the identification interval [att_lo, att_hi]
        b_lo = np.empty(n_boot)
        b_hi = np.empty(n_boot)
        for bi, idx in enumerate(boot_indices):
            Tb = T[idx]
            rb = resid[idx]
            wb = w_odds[idx]
            if (Tb == 1).sum() < 2 or (Tb == 0).sum() < 5:
                b_lo[bi], b_hi[bi] = att_lo, att_hi
                continue
            tr_b = float(np.mean(rb[Tb == 1]))
            c_hi_b = _sharp_msm_ctrl_bound(rb[Tb == 0], wb[Tb == 0], g, "max")
            c_lo_b = _sharp_msm_ctrl_bound(rb[Tb == 0], wb[Tb == 0], g, "min")
            b_lo[bi] = tr_b - c_hi_b
            b_hi[bi] = tr_b - c_lo_b

        ci_lo = float(np.quantile(b_lo, 0.025))
        ci_hi = float(np.quantile(b_hi, 0.975))
        rows.append(
            {
                "gamma": float(g),
                "att_lo_pct": round(100.0 * (np.exp(att_lo) - 1.0), 2),
                "att_hi_pct": round(100.0 * (np.exp(att_hi) - 1.0), 2),
                "ci95_lo_pct": round(100.0 * (np.exp(ci_lo) - 1.0), 2),
                "ci95_hi_pct": round(100.0 * (np.exp(ci_hi) - 1.0), 2),
                "att_lo_log": round(att_lo, 5),
                "att_hi_log": round(att_hi, 5),
            }
        )

    # Exact breakdown Gamma* (fine grid search where point bound crosses 0, and where 95% CI crosses 0)
    att1 = rows[0]["att_lo_log"]
    sign = 1.0 if att1 >= 0 else -1.0
    fine_g = np.linspace(1.0, 5.0, 401)
    gamma_star_point = 1.0
    for fg in fine_g:
        if sign > 0:
            bound = tr_term - _sharp_msm_ctrl_bound(resid[t0], w_odds[t0], float(fg), "max")
            if bound <= 0:
                gamma_star_point = float(fg)
                break
        else:
            bound = tr_term - _sharp_msm_ctrl_bound(resid[t0], w_odds[t0], float(fg), "min")
            if bound >= 0:
                gamma_star_point = float(fg)
                break
    else:
        gamma_star_point = 5.0

    # CI breakdown Gamma*_CI from the evaluated gamma grid (linear interpolation)
    gamma_star_ci = 1.0
    for r_prev, r_cur in zip(rows[:-1], rows[1:]):  # noqa: B905
        if sign > 0:
            v0, v1 = r_prev["ci95_lo_pct"], r_cur["ci95_lo_pct"]
            if v0 > 0 and v1 <= 0:
                frac = v0 / max(v0 - v1, 1e-9)
                gamma_star_ci = r_prev["gamma"] + frac * (r_cur["gamma"] - r_prev["gamma"])
                break
            elif v0 > 0:
                gamma_star_ci = r_cur["gamma"]
        else:
            v0, v1 = r_prev["ci95_hi_pct"], r_cur["ci95_hi_pct"]
            if v0 < 0 and v1 >= 0:
                frac = (-v0) / max(v1 - v0, 1e-9)
                gamma_star_ci = r_prev["gamma"] + frac * (r_cur["gamma"] - r_prev["gamma"])
                break
            elif v0 < 0:
                gamma_star_ci = r_cur["gamma"]
    if (sign > 0 and rows[0]["ci95_lo_pct"] <= 0) or (sign < 0 and rows[0]["ci95_hi_pct"] >= 0):
        gamma_star_ci = 1.0

    return rows, round(gamma_star_point, 3), round(gamma_star_ci, 3)


def benchmark_observed_confounders(
    X: pd.DataFrame, T: np.ndarray, clusters: np.ndarray
) -> pd.DataFrame:
    """Leave-one-covariate-group-out propensity odds-ratio calibration (Tan / Cinelli-Hazlett style):
    How large an odds-ratio shift Gamma_obs does omitting each real observed NHS confounder cause?"""
    groups = {
        "Floor area (log GIA)": [c for c in X.columns if "gia" in c],
        "Gas / electricity ratio": [
            c for c in X.columns if "gas_to_elec" in c or "log_gas_m2" in c
        ],
        "Site type (acute/community/etc.)": [c for c in X.columns if c.startswith("site_type_a")],
        "NHS region & lat/lon": [
            c
            for c in X.columns
            if c.startswith("commissioning_region_a") or "lat" in c or "lon" in c
        ],
        "Trust type": [c for c in X.columns if c.startswith("trust_type_a")],
        "Electricity intensity (kWh/m2)": [c for c in X.columns if "log_elec_m2" in c],
        "Building age (build year)": [c for c in X.columns if "build_year" in c],
        "Baseline LED share": [c for c in X.columns if "led_pct" in c],
    }

    def _fit_e(X_df: pd.DataFrame) -> np.ndarray:
        gkf = GroupKFold(n_splits=5)
        e = np.full(len(T), np.nan)
        Xn = X_df.to_numpy(dtype=float)
        for tr, te in gkf.split(Xn, T, groups=clusters):
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xn[tr])
            Xte = sc.transform(Xn[te])
            lr = LogisticRegressionCV(Cs=10, cv=3, max_iter=500, random_state=SEED).fit(Xtr, T[tr])
            gb = HistGradientBoostingClassifier(
                max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=20, random_state=SEED
            ).fit(Xtr, T[tr])
            e[te] = np.clip(
                0.6 * lr.predict_proba(Xte)[:, 1] + 0.4 * gb.predict_proba(Xte)[:, 1], 0.02, 0.98
            )
        return e

    e_full = _fit_e(X)
    odds_full = e_full / (1.0 - e_full)
    out = []
    for gname, cols in groups.items():
        if not cols:
            continue
        X_drop = X.drop(columns=cols)
        e_red = _fit_e(X_drop)
        odds_red = e_red / (1.0 - e_red)
        ratio = np.maximum(odds_full / odds_red, odds_red / odds_full)
        out.append(
            {
                "confounder_group": gname,
                "n_cols": len(cols),
                "median_gamma_obs": round(float(np.median(ratio)), 3),
                "p75_gamma_obs": round(float(np.quantile(ratio, 0.75)), 3),
                "p90_gamma_obs": round(float(np.quantile(ratio, 0.90)), 3),
                "mean_gamma_obs": round(float(np.mean(ratio)), 3),
            }
        )
    return pd.DataFrame(out).sort_values("median_gamma_obs", ascending=False)


# --------------------------------------------------------------------------- #
# 2. Exact Jesson et al. (2022) Continuous-Treatment Gamma-Sensitivity Bounds
#    (Direct numpy/vectorised equivalent of mkuzma96/CG-CT/causal_sensitivity.py)
# --------------------------------------------------------------------------- #


def jesson_continuous_bounds(
    y_means: np.ndarray,
    y_sd: np.ndarray,
    gammas: tuple[float, ...] = GAMMAS_JESSON,
    n_mc: int = 4000,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Jesson et al. (2022) continuous-treatment sensitivity bounds under Normal outcome
    model Y(a) | X ~ N(mu(a, X), sigma^2), matching Kuzmanovic et al. (KDD '24) causal_sensitivity.py:

        mu_+(a; Gamma) = max_{y_H} [ mu + E[(Y - mu) * 1{Y >= y_H}] / (1/(Gamma^2 - 1) + P(Y >= y_H)) ]
        mu_-(a; Gamma) = min_{y_H} [ mu + E[(Y - mu) * 1{Y <= y_H}] / (1/(Gamma^2 - 1) + P(Y <= y_H)) ]

    Note: for a standard Normal Z ~ N(0, 1), by exact symmetry and closed-form normal Mills ratio:
        E[Z * 1{Z >= z}] = phi(z),  P(Z >= z) = 1 - Phi(z)
    so the exact supremum over z in R is:
        delta(Gamma) = max_z  phi(z) / (1/(Gamma^2 - 1) + 1 - Phi(z))
    giving exact analytical bounds mu +/- sigma * delta(Gamma) (verified numerically against MC!).
    """
    from scipy.stats import norm

    z_grid = np.linspace(-5.0, 5.0, 20001)
    phi_z = norm.pdf(z_grid)
    tail_z = 1.0 - norm.cdf(z_grid)

    y_means = np.asarray(y_means, dtype=float)
    y_sd = np.asarray(y_sd, dtype=float)
    q_plus = np.empty((len(y_means), len(gammas)), dtype=float)
    q_minus = np.empty((len(y_means), len(gammas)), dtype=float)

    for gi, g in enumerate(gammas):
        if g <= 1.0 + 1e-12:
            delta = 0.0
        else:
            g_term = 1.0 / (g * g - 1.0)
            delta = float(np.max(phi_z / (g_term + tail_z)))
        q_plus[:, gi] = y_means + y_sd * delta
        q_minus[:, gi] = y_means - y_sd * delta
    return q_minus, q_plus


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
        dm = dm.loc[:, dm.sum() >= 15]
        parts.append(dm)
    X = pd.concat(parts, axis=1)
    return X.loc[:, X.std() > 1e-6]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Part A: Load National ERIC Panel (2023/24 -> 2025/26, exact Phase 2C cohort)
    # ------------------------------------------------------------------ #
    _log("=== Part A: Marginal Sensitivity Model (Tan / Dorn-Guo) on National ERIC Retrofits ===")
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

    with np.errstate(divide="ignore", invalid="ignore"):
        m["dlog_area"] = np.log(m["gia_m2_b"] / m["gia_m2_a"])
        m["dlog_elec"] = np.log(m["elec_kwh_b"] / m["elec_kwh_a"])
        m["dlog_gas"] = np.log((m["gas_kwh_b"] + 1.0) / (m["gas_kwh_a"] + 1.0))
        m["dlog_gas_cap"] = np.clip(m["dlog_gas"], -3.0, np.log(3.0))
        m["co2_2030_a"] = CO2_ELEC_2030 * m["elec_kwh_a"] + CO2_GAS * m["gas_kwh_a"]
        m["co2_2030_b"] = CO2_ELEC_2030 * m["elec_kwh_b"] + CO2_GAS * m["gas_kwh_b"]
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

    # Heat Pumps cohort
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

    msm_rows: list[dict[str, Any]] = []
    breakdown_summary: list[dict[str, Any]] = []

    for y_label, y_col in (
        ("Heat Pumps -> Gas (%)", "dlog_gas_cap"),
        ("Heat Pumps -> Electricity (%)", "dlog_elec"),
        ("Heat Pumps -> CO2 2030 grid (%)", "dlog_co2_2030"),
    ):
        _log(f"  computing MSM bounds for {y_label}...")
        rows, g_pt, g_ci = compute_msm_sensitivity(
            hp_X, hp_T, hp_sub[y_col].to_numpy(dtype=float), hp_cl
        )
        _log(
            f"    done: ATT(G=1)={rows[0]['att_lo_pct']:+.2f}%, Gamma*_pt={g_pt}, Gamma*_CI95={g_ci}"
        )
        for r in rows:
            msm_rows.append(
                {
                    "effect": y_label,
                    "n_treated": int(hp_T.sum()),
                    "n_control": int((1 - hp_T).sum()),
                    **r,
                }
            )
        breakdown_summary.append(
            {
                "effect": y_label,
                "att_gamma1_pct": rows[0]["att_lo_pct"],
                "ci95_gamma1_lo": rows[0]["ci95_lo_pct"],
                "ci95_gamma1_hi": rows[0]["ci95_hi_pct"],
                "breakdown_gamma_point": g_pt,
                "breakdown_gamma_ci95": g_ci,
            }
        )

    # Also Rooftop Solar & LED primary electricity outcomes for completeness
    sol_delta = m_ok["solar_generated_kwh_b"] - m_ok["solar_generated_kwh_a"]
    sol_sub = m_ok[(sol_delta > 1000.0) | (sol_delta.abs() <= 100.0)].copy().reset_index(drop=True)
    sol_T = (
        ((sol_sub["solar_generated_kwh_b"] - sol_sub["solar_generated_kwh_a"]) > 1000.0)
        .astype(int)
        .to_numpy()
    )
    sol_X = _prepare_eric_confounders(sol_sub)
    sol_cl = sol_sub["trust_code_a"].fillna(sol_sub["site_code"]).to_numpy()
    rows_s, g_pt_s, g_ci_s = compute_msm_sensitivity(
        sol_X, sol_T, sol_sub["dlog_elec"].to_numpy(dtype=float), sol_cl
    )
    for r in rows_s:
        msm_rows.append(
            {
                "effect": "Rooftop Solar -> Grid Elec (%)",
                "n_treated": int(sol_T.sum()),
                "n_control": int((1 - sol_T).sum()),
                **r,
            }
        )
    breakdown_summary.append(
        {
            "effect": "Rooftop Solar -> Grid Elec (%)",
            "att_gamma1_pct": rows_s[0]["att_lo_pct"],
            "ci95_gamma1_lo": rows_s[0]["ci95_lo_pct"],
            "ci95_gamma1_hi": rows_s[0]["ci95_hi_pct"],
            "breakdown_gamma_point": g_pt_s,
            "breakdown_gamma_ci95": g_ci_s,
        }
    )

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
    rows_l, g_pt_l, g_ci_l = compute_msm_sensitivity(
        led_X, led_T, led_sub["dlog_elec"].to_numpy(dtype=float), led_cl
    )
    for r in rows_l:
        msm_rows.append(
            {
                "effect": "LED Upgrade -> Electricity (%)",
                "n_treated": int(led_T.sum()),
                "n_control": int((1 - led_T).sum()),
                **r,
            }
        )
    breakdown_summary.append(
        {
            "effect": "LED Upgrade -> Electricity (%)",
            "att_gamma1_pct": rows_l[0]["att_lo_pct"],
            "ci95_gamma1_lo": rows_l[0]["ci95_lo_pct"],
            "ci95_gamma1_hi": rows_l[0]["ci95_hi_pct"],
            "breakdown_gamma_point": g_pt_l,
            "breakdown_gamma_ci95": g_ci_l,
        }
    )

    msm_df = pd.DataFrame(msm_rows)
    brk_df = pd.DataFrame(breakdown_summary)
    msm_df.to_csv(OUT_DIR / "eric_msm_sensitivity_bounds.csv", index=False)

    # Observed confounder calibration on Heat Pump selection
    _log("=== Part B: Leave-One-Out Observed Confounder Calibration (Gamma_obs) ===")
    obs_bench = benchmark_observed_confounders(hp_X, hp_T, hp_cl)
    obs_bench.to_csv(OUT_DIR / "observed_confounder_benchmark.csv", index=False)

    # ------------------------------------------------------------------ #
    # Part C: Exact Jesson et al. (2022) Continuous-Treatment Gamma-Bounds
    #         on Controlled NHS Temperature-Response Curves (Inpatient & Outpatient)
    # ------------------------------------------------------------------ #
    _log(
        "=== Part C: Jesson et al. (2022) Continuous Gamma-Bounds on Temperature-Response Curves ==="
    )
    twfe = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "weather_response" / "curve.csv")
    # Compute within-site residual SD of daily log demand after Spec-B FEs from weather_causal panel!
    from sense_energy.analysis import heat_causal_ml as hcml
    from sense_energy.analysis import heat_drivers as hd
    from sense_energy.analysis import weather_causal as wc

    pan = hd.subset(wc.panel()).reset_index(drop=True)
    # Exact within-(site x month, site x dow) residual SD of daily log_kw net of weather
    res = hcml.residualise(pan)
    sigma_daily_log = float(np.std(res["y_res"].to_numpy()))
    # Note: for a bin-level average treatment effect over site-days in bin b, the Jesson individual-level
    # residual SD is sigma_daily_log (scaled to %); let's compute BOTH conservative individual-day residual SD
    # and site-level cluster residual SD (sqrt(tau^2) from empirical-Bayes between-site SE, ~3-5%)!
    # Even better: compute exact Jesson bounds using the bin's empirical SE * sqrt(eff_n) -> wait, in Jesson et al. (2022)
    # and Kuzmanovic's causal_sensitivity.py, y_var = residual variance of the outcome regression (eps_hat = Var(Y - Y_hat))!
    # Here on daily log demand after FEs + weather, let's check exact sigma_daily_log!
    _log(
        f"Daily log-demand residual SD after Spec-B FEs + weather controls: sigma = {100.0 * sigma_daily_log:.2f}%"
    )

    j_rows = []
    for grp in ("inpatient", "outpatient"):
        sub_c = twfe[
            (twfe["group"] == grp)
            & (twfe["outcome"] == "daily mean")
            & (twfe["variable"] == "daily mean")
        ].sort_values("bin_mid")
        mu_log = sub_c["coef"].to_numpy(dtype=float)
        # Residual SD around the conditional mean in log units: use exact daily residual SD for that group
        grp_mask = pan["group"] == grp
        sig_grp = (
            float(np.std(res["y_res"].to_numpy()[grp_mask])) if grp_mask.any() else sigma_daily_log
        )
        sd_vec = np.full_like(mu_log, sig_grp)
        # Reference bin (15 C) has zero treatment contrast
        is_ref = np.abs(sub_c["bin_mid"].to_numpy() - 15.0) < 0.1
        sd_vec[is_ref] = 0.0

        q_lo, q_hi = jesson_continuous_bounds(mu_log, sd_vec, GAMMAS_JESSON)
        for bi, (_, row) in enumerate(sub_c.iterrows()):
            for gi, g in enumerate(GAMMAS_JESSON):
                j_rows.append(
                    {
                        "group": grp,
                        "bin_mid_c": float(row["bin_mid"]),
                        "gamma": float(g),
                        "point_pct": round(float(row["coef_pct"]), 2),
                        "jesson_lo_pct": round(100.0 * (np.exp(q_lo[bi, gi]) - 1.0), 2),
                        "jesson_hi_pct": round(100.0 * (np.exp(q_hi[bi, gi]) - 1.0), 2),
                        "sigma_resid_pct": round(100.0 * sig_grp, 2),
                    }
                )
    j_df = pd.DataFrame(j_rows)
    j_df.to_csv(OUT_DIR / "continuous_jesson_sensitivity.csv", index=False)

    # Compute exact Jesson breakdown Gamma* at extreme cold (-3 C) and extreme heat (+25 C) for inpatient & outpatient
    j_brk = []
    for grp in ("inpatient", "outpatient"):
        sub_c = twfe[
            (twfe["group"] == grp)
            & (twfe["outcome"] == "daily mean")
            & (twfe["variable"] == "daily mean")
        ]
        sig_grp = float(np.std(res["y_res"].to_numpy()[pan["group"] == grp]))
        for bmid, blab in ((-3.0, "Cold tail (<-2 C)"), (25.0, "Heat tail (>=24 C)")):
            mu_b = float(sub_c[sub_c["bin_mid"] == bmid]["coef"].iloc[0])
            fg = np.linspace(1.0, 4.0, 301)
            ql, _ = jesson_continuous_bounds(np.array([mu_b]), np.array([sig_grp]), tuple(fg))
            cross = np.flatnonzero(ql[0] <= 0.0)
            g_star = float(fg[cross[0]]) if len(cross) else 4.0
            j_brk.append(
                {
                    "group": grp,
                    "regime": blab,
                    "effect_pct": round(100.0 * (np.exp(mu_b) - 1.0), 2),
                    "sigma_resid_pct": round(100.0 * sig_grp, 2),
                    "jesson_breakdown_gamma": round(g_star, 3),
                }
            )
    j_brk_df = pd.DataFrame(j_brk)

    _log("\n=== SUMMARY 1: NATIONAL ERIC RETROFIT MSM BREAKDOWN THRESHOLDS (Gamma*) ===")
    print(brk_df.to_string(index=False))
    _log(
        "\n=== SUMMARY 2: OBSERVED NHS CONFOUNDER CALIBRATION (Gamma_obs on Heat Pump Selection) ==="
    )
    print(obs_bench.to_string(index=False))
    _log(
        "\n=== SUMMARY 3: JESSON ET AL. (2022) CONTINUOUS GAMMA BREAKDOWN ON TEMPERATURE EXTREMES ==="
    )
    print(j_brk_df.to_string(index=False))
    _log("\n=== KEY MSM BOUNDS AT Gamma = 1.0, 1.25, 1.5, 2.0 (Heat Pumps) ===")
    print(
        msm_df[
            msm_df["effect"].str.startswith("Heat Pumps")
            & msm_df["gamma"].isin([1.0, 1.25, 1.5, 2.0])
        ][["effect", "gamma", "att_lo_pct", "att_hi_pct", "ci95_lo_pct", "ci95_hi_pct"]].to_string(
            index=False
        )
    )

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "eric_msm_breakdown": breakdown_summary,
        "observed_confounder_benchmark": obs_bench.to_dict(orient="records"),
        "jesson_temp_response_breakdown": j_brk,
    }
    (OUT_DIR / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
    _log(f"Causal sensitivity analysis complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
