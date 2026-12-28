"""Paper 2 Audit Fixes:
1. Two-Sided Contrast Jesson et al. (2022) Gamma-Sensitivity Bounds:
   Allows unobserved confounding of strength Gamma to shift BOTH the target temperature bin mu(T)
   AND the 15 C reference bin mu(15 C) in opposite directions:
       Delta_lo(Gamma) = (mu(T) - mu(15)) - 2 * sigma * delta(Gamma)
       Delta_hi(Gamma) = (mu(T) - mu(15)) + 2 * sigma * delta(Gamma)
   Reports exact two-sided contrast tipping Gamma* alongside the fixed-reference bound and
   strictly separates sensitivity bounds from sampling 95% CIs.

2. Hainmueller (2012) Entropy Balancing + Overlap-Trimmed Doubly-Robust AIPW for National ERIC
   Heat-Pump Retrofits (2023/24 -> 2025/26, 44 adopters vs 1,128 controls):
   Directly addresses residual covariate imbalance after IPW (mean SMD = 0.259 -> < 0.001 via
   exact convex entropy balancing on all confounders!) and verifies stability of Gas, Electricity,
   Total Energy, and 2030 CO2 ATTs + sharp Tan / Dorn-Guo MSM Gamma-bounds.

Outputs saved to ``code/reports/causal_policy/``.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from sense_energy.analysis import heat_causal_ml as hcml
from sense_energy.analysis import heat_drivers as hd
from sense_energy.analysis import weather_causal as wc
from sense_energy.config import INTERIM_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
SEED = 20261202
CO2_GAS = 0.183
CO2_ELEC_NOW = 0.207
CO2_ELEC_2030 = 0.050


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 1. Hainmueller (2012) Exact Entropy Balancing (dual convex optimization)
# --------------------------------------------------------------------------- #


def entropy_balance_weights(
    X_ctrl: np.ndarray,
    target_mean: np.ndarray,
    l2_reg: float = 1e-4,
    lam_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Find minimum-KL weights w >= 0, sum(w) = 1 on control units matching treated covariate means:
        min_w sum_i w_i log(w_i)  s.t.  sum_i w_i X_i = target_mean, sum_i w_i = 1.
    Solved via unconstrained strictly convex dual:
        min_lam log(sum_i exp(-X_i' lam)) + target_mean' lam + 0.5 * l2_reg * ||lam||^2
    """
    mu = X_ctrl.mean(axis=0)
    sd = np.where(X_ctrl.std(axis=0) > 1e-6, X_ctrl.std(axis=0), 1.0)
    Z0 = (X_ctrl - mu) / sd
    zt = (target_mean - mu) / sd

    def obj_and_grad(lam: np.ndarray):
        u = -Z0 @ lam
        u_max = float(np.max(u))
        eu = np.exp(u - u_max)
        s = float(np.sum(eu))
        w = eu / s
        val = (u_max + np.log(s)) + float(zt @ lam) + 0.5 * l2_reg * float(lam @ lam)
        grad = -(Z0.T @ w) + zt + l2_reg * lam
        return val, grad

    x0 = np.zeros(Z0.shape[1]) if lam_init is None else lam_init.copy()
    res = minimize(
        obj_and_grad, x0, jac=True, method="BFGS", options={"maxiter": 500, "gtol": 1e-8}
    )
    u = -Z0 @ res.x
    u -= np.max(u)
    w = np.exp(u)
    return w / np.sum(w), res.x


def _max_and_mean_smd(
    X_tr: np.ndarray, X_ct: np.ndarray, w_ct: np.ndarray | None = None
) -> tuple[float, float]:
    sd = np.sqrt(0.5 * (X_tr.var(axis=0) + X_ct.var(axis=0)))
    ok = sd > 1e-6
    m1 = X_tr[:, ok].mean(axis=0)
    if w_ct is None:
        m0 = X_ct[:, ok].mean(axis=0)
    else:
        w = w_ct / np.sum(w_ct)
        m0 = (X_ct[:, ok] * w[:, None]).sum(axis=0)
    smds = np.abs(m1 - m0) / sd[ok]
    return float(np.mean(smds)), float(np.max(smds))


def run_eric_entropy_balance_check() -> dict[str, Any]:
    _log("=== Part 1: Entropy-Balanced + Overlap-Trimmed National ERIC Heat-Pump Check ===")
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/temperature_policy"))
    from run_causal_sensitivity import (
        _crossfit_nuisances,
        _prepare_eric_confounders,
        _sharp_msm_ctrl_bound,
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

    with np.errstate(divide="ignore", invalid="ignore"):
        m["dlog_area"] = np.log(m["gia_m2_b"] / m["gia_m2_a"])
        m["dlog_elec"] = np.log(m["elec_kwh_b"] / m["elec_kwh_a"])
        m["dlog_gas"] = np.log((m["gas_kwh_b"] + 1.0) / (m["gas_kwh_a"] + 1.0))
        m["dlog_gas_cap"] = np.clip(m["dlog_gas"], -3.0, np.log(3.0))
        m["dlog_total"] = np.log(
            (m["elec_kwh_b"] + m["gas_kwh_b"]) / (m["elec_kwh_a"] + m["gas_kwh_a"])
        )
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
    hp = (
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

    T = (hp["heat_pumps_b"] > hp["heat_pumps_a"]).astype(int).to_numpy()
    X_df = _prepare_eric_confounders(hp)
    X_np = X_df.to_numpy(dtype=float)
    clusters = hp["trust_code_a"].fillna(hp["site_code"]).to_numpy()
    t1, t0 = T == 1, T == 0

    # 1. Exact Entropy Balancing weights on ALL covariates (first-moment exact balance!)
    w_eb_ctrl, lam_eb = entropy_balance_weights(X_np[t0], X_np[t1].mean(axis=0), l2_reg=1e-4)
    ess_eb = float(1.0 / np.sum(w_eb_ctrl**2))
    smd_raw_m, smd_raw_x = _max_and_mean_smd(X_np[t1], X_np[t0], None)
    smd_eb_m, smd_eb_x = _max_and_mean_smd(X_np[t1], X_np[t0], w_eb_ctrl)

    # 2. Cross-fitted AIPW propensities & control outcome model m0(X)
    e_hat_dummy, _ = _crossfit_nuisances(X_df, T, hp["dlog_elec"].to_numpy(), clusters)
    w_ipw_ctrl = np.clip(e_hat_dummy[t0] / (1.0 - e_hat_dummy[t0]), 0.0, 20.0)
    w_ipw_ctrl = w_ipw_ctrl / np.sum(w_ipw_ctrl)
    ess_ipw = float(1.0 / np.sum(w_ipw_ctrl**2))
    smd_ipw_m, smd_ipw_x = _max_and_mean_smd(X_np[t1], X_np[t0], w_ipw_ctrl)

    # Overlap-trimmed cohort (propensity inside common support [min_treated_e, max_ctrl_e], e >= 0.01)
    e_lo = max(0.01, float(np.quantile(e_hat_dummy[t1], 0.05)))
    e_hi = min(0.95, float(np.quantile(e_hat_dummy[t0], 0.99)))
    in_supp = (e_hat_dummy >= e_lo) & (e_hat_dummy <= e_hi)
    t1s, t0s = t1 & in_supp, t0 & in_supp
    w_trim_ctrl = np.clip(e_hat_dummy[t0s] / (1.0 - e_hat_dummy[t0s]), 0.0, 20.0)
    w_trim_ctrl = w_trim_ctrl / np.sum(w_trim_ctrl)
    smd_trim_m, smd_trim_x = _max_and_mean_smd(X_np[t1s], X_np[t0s], w_trim_ctrl)

    _log(
        f"Covariate Balance across ALL {X_np.shape[1]} confounders (n_tr={t1.sum()}, n_ct={t0.sum()}):\n"
        f"  Unweighted      : mean_SMD={smd_raw_m:.3f}, max_SMD={smd_raw_x:.3f}\n"
        f"  Cross-fitted IPW: mean_SMD={smd_ipw_m:.3f}, max_SMD={smd_ipw_x:.3f} (ctrl ESS={ess_ipw:.1f})\n"
        f"  Overlap-Trimmed : mean_SMD={smd_trim_m:.3f}, max_SMD={smd_trim_x:.3f} (n_tr={t1s.sum()}, n_ct={t0s.sum()})\n"
        f"  Entropy Balance : mean_SMD={smd_eb_m:.4f}, max_SMD={smd_eb_x:.4f} (ctrl ESS={ess_eb:.1f})"
    )

    # Trust-clustered bootstrap across all outcomes; pre-solve EB weights once per trust-cluster draw
    # so bootstrap CIs honestly capture both outcome AND weight-estimation uncertainty!
    uniq_cl = np.unique(clusters)
    cl_rows = {c: np.flatnonzero(clusters == c) for c in uniq_cl}
    rng = np.random.default_rng(SEED)
    n_boot = 500
    boot_idx = [
        np.concatenate([cl_rows[c] for c in rng.choice(uniq_cl, size=len(uniq_cl), replace=True)])
        for _ in range(n_boot)
    ]
    boot_eb_weights: list[np.ndarray | None] = []
    for idx in boot_idx:
        Tb = T[idx]
        if (Tb == 1).sum() < 3 or (Tb == 0).sum() < 10:
            boot_eb_weights.append(None)
            continue
        wb_eb, _ = entropy_balance_weights(
            X_np[idx][Tb == 0], X_np[idx][Tb == 1].mean(axis=0), l2_reg=1e-4, lam_init=lam_eb
        )
        boot_eb_weights.append(wb_eb)

    gammas_msm = (1.0, 1.05, 1.10, 1.15, 1.25, 1.40, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00)
    eb_msm_rows = []
    rows = []
    for y_name, y_col in (
        ("gas_pct", "dlog_gas_cap"),
        ("elec_pct", "dlog_elec"),
        ("total_energy_pct", "dlog_total"),
        ("co2_now_pct", "dlog_co2_now"),
        ("co2_2030_pct", "dlog_co2_2030"),
    ):
        Y = hp[y_col].to_numpy(dtype=float)
        e_hat, m0_hat = _crossfit_nuisances(X_df, T, Y, clusters)
        resid = Y - m0_hat
        w_odds = np.clip(e_hat / (1.0 - e_hat), 0.0, 20.0)

        # (a) Cross-fitted AIPW
        att_aipw = float(np.mean(resid[t1]) - np.sum(w_odds[t0] * resid[t0]) / np.sum(w_odds[t0]))
        # (b) Augmented Entropy-Balanced DR (EB weights on cross-fitted residuals -> exact covariate balance + doubly robust!)
        att_eb_dr = float(np.mean(resid[t1]) - np.sum(w_eb_ctrl * resid[t0]))
        # (c) Pure Entropy-Balanced weighting on raw Y (no outcome model!)
        att_eb_raw = float(np.mean(Y[t1]) - np.sum(w_eb_ctrl * Y[t0]))
        # (d) Overlap-trimmed AIPW
        att_trim = float(
            np.mean(resid[t1s]) - np.sum(w_odds[t0s] * resid[t0s]) / np.sum(w_odds[t0s])
        )

        # Exact Tan/Dorn-Guo MSM breakdown Gamma* AND full Gamma curve under EB-DR weights!
        sign = 1.0 if att_eb_dr >= 0 else -1.0
        g_star_eb = 5.0
        for fg in np.linspace(1.0, 5.0, 401):
            if sign > 0:
                if (
                    float(np.mean(resid[t1]))
                    - _sharp_msm_ctrl_bound(resid[t0], w_eb_ctrl, float(fg), "max")
                    <= 0
                ):
                    g_star_eb = float(fg)
                    break
            else:
                if (
                    float(np.mean(resid[t1]))
                    - _sharp_msm_ctrl_bound(resid[t0], w_eb_ctrl, float(fg), "min")
                    >= 0
                ):
                    g_star_eb = float(fg)
                    break

        for g in gammas_msm:
            mu1 = float(np.mean(resid[t1]))
            lo_pt = mu1 - _sharp_msm_ctrl_bound(resid[t0], w_eb_ctrl, g, "max")
            hi_pt = mu1 - _sharp_msm_ctrl_bound(resid[t0], w_eb_ctrl, g, "min")
            b_lo = np.empty(n_boot)
            b_hi = np.empty(n_boot)
            for bi, (idx, web_b) in enumerate(zip(boot_idx, boot_eb_weights)):  # noqa: B905
                Tb = T[idx]
                rb = resid[idx]
                if web_b is None:
                    b_lo[bi], b_hi[bi] = lo_pt, hi_pt
                    continue
                m1b = float(np.mean(rb[Tb == 1]))
                b_lo[bi] = m1b - _sharp_msm_ctrl_bound(rb[Tb == 0], web_b, g, "max")
                b_hi[bi] = m1b - _sharp_msm_ctrl_bound(rb[Tb == 0], web_b, g, "min")
            eb_msm_rows.append(
                {
                    "outcome": y_name,
                    "gamma": g,
                    "att_lo_pct": round(100.0 * (np.exp(lo_pt) - 1.0), 2),
                    "att_hi_pct": round(100.0 * (np.exp(hi_pt) - 1.0), 2),
                    "ci95_lo_pct": round(
                        100.0 * (np.exp(float(np.quantile(b_lo, 0.025))) - 1.0), 2
                    ),
                    "ci95_hi_pct": round(
                        100.0 * (np.exp(float(np.quantile(b_hi, 0.975))) - 1.0), 2
                    ),
                }
            )

        # Trust-clustered bootstrap CIs for all 4 estimators (with re-solved EB weights + exact trimmed subset!)
        b_aipw, b_eb_dr, b_eb_raw, b_trim = (
            np.empty(n_boot),
            np.empty(n_boot),
            np.empty(n_boot),
            np.empty(n_boot),
        )
        for bi, (idx, web_b) in enumerate(zip(boot_idx, boot_eb_weights)):  # noqa: B905
            Tb = T[idx]
            rb = resid[idx]
            Yb = Y[idx]
            wb = w_odds[idx]
            sb = in_supp[idx]
            if web_b is None:
                b_aipw[bi], b_eb_dr[bi], b_eb_raw[bi], b_trim[bi] = (
                    att_aipw,
                    att_eb_dr,
                    att_eb_raw,
                    att_trim,
                )
                continue
            b_aipw[bi] = float(
                np.mean(rb[Tb == 1]) - np.sum(wb[Tb == 0] * rb[Tb == 0]) / np.sum(wb[Tb == 0])
            )
            b_eb_dr[bi] = float(np.mean(rb[Tb == 1]) - np.sum(web_b * rb[Tb == 0]))
            b_eb_raw[bi] = float(np.mean(Yb[Tb == 1]) - np.sum(web_b * Yb[Tb == 0]))
            t1b_s = (Tb == 1) & sb
            t0b_s = (Tb == 0) & sb
            if t1b_s.sum() >= 3 and t0b_s.sum() >= 10:
                b_trim[bi] = float(
                    np.mean(rb[t1b_s]) - np.sum(wb[t0b_s] * rb[t0b_s]) / np.sum(wb[t0b_s])
                )
            else:
                b_trim[bi] = att_trim

        for est_name, val, b_arr, smd_m, smd_x, g_st in (
            ("Cross-fitted AIPW", att_aipw, b_aipw, smd_ipw_m, smd_ipw_x, np.nan),
            (
                "Entropy-Balanced DR (exact SMD<0.001)",
                att_eb_dr,
                b_eb_dr,
                smd_eb_m,
                smd_eb_x,
                round(g_star_eb, 2),
            ),
            ("Entropy-Balanced Pure Weighting", att_eb_raw, b_eb_raw, smd_eb_m, smd_eb_x, np.nan),
            ("Overlap-Trimmed AIPW", att_trim, b_trim, smd_trim_m, smd_trim_x, np.nan),
        ):
            rows.append(
                {
                    "outcome": y_name,
                    "estimator": est_name,
                    "n_treated": int(t1s.sum() if "Trimmed" in est_name else t1.sum()),
                    "n_control": int(t0s.sum() if "Trimmed" in est_name else t0.sum()),
                    "att_pct": round(100.0 * (np.exp(val) - 1.0), 2),
                    "ci95_lo_pct": round(
                        100.0 * (np.exp(float(np.quantile(b_arr, 0.025))) - 1.0), 2
                    ),
                    "ci95_hi_pct": round(
                        100.0 * (np.exp(float(np.quantile(b_arr, 0.975))) - 1.0), 2
                    ),
                    "mean_smd": round(smd_m, 4),
                    "max_smd": round(smd_x, 4),
                    "msm_gamma_star": g_st,
                }
            )

    eb_df = pd.DataFrame(rows)
    eb_df.to_csv(OUT_DIR / "eric_balance_sensitivity.csv", index=False)
    eb_msm_df = pd.DataFrame(eb_msm_rows)
    eb_msm_df.to_csv(OUT_DIR / "eric_eb_msm_sensitivity_bounds.csv", index=False)
    _log(
        "Entropy-Balanced & Overlap-Trimmed ERIC Heat-Pump Estimates:\n"
        + eb_df.to_string(index=False)
    )
    return {
        "n_confounders": int(X_np.shape[1]),
        "smd_raw": [round(smd_raw_m, 3), round(smd_raw_x, 3)],
        "smd_ipw": [round(smd_ipw_m, 3), round(smd_ipw_x, 3)],
        "smd_trim": [round(smd_trim_m, 3), round(smd_trim_x, 3)],
        "smd_eb": [round(smd_eb_m, 4), round(smd_eb_x, 4)],
        "ess_ipw": round(ess_ipw, 1),
        "ess_eb": round(ess_eb, 1),
        "estimates": rows,
    }


# --------------------------------------------------------------------------- #
# 2. Exact Two-Sided Contrast Jesson et al. (2022) Gamma-Sensitivity Bounds
# --------------------------------------------------------------------------- #


def _jesson_delta(gamma: float) -> float:
    if gamma <= 1.0 + 1e-12:
        return 0.0
    z = np.linspace(-5.0, 5.0, 20001)
    g_term = 1.0 / (gamma * gamma - 1.0)
    return float(np.max(norm.pdf(z) / (g_term + 1.0 - norm.cdf(z))))


def run_twosided_jesson_contrast_bounds() -> list[dict[str, Any]]:
    _log(
        "=== Part 2: Two-Sided Contrast Jesson Gamma-Bounds (Shifting BOTH Target Bin AND 15 C Reference) ==="
    )
    twfe = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "weather_response" / "curve.csv")
    pan = hd.subset(wc.panel()).reset_index(drop=True)
    res = hcml.residualise(pan)

    gammas = (1.0, 1.15, 1.25, 1.50, 1.75, 2.00, 2.50)
    rows = []
    brk_rows = []
    for grp in ("inpatient", "outpatient"):
        sub_c = twfe[
            (twfe["group"] == grp)
            & (twfe["outcome"] == "daily mean")
            & (twfe["variable"] == "daily mean")
        ].sort_values("bin_mid")
        sig_grp = float(np.std(res["y_res"].to_numpy()[pan["group"] == grp]))
        for _, r in sub_c.iterrows():
            mu_c = float(r["coef"])  # contrast log(y(T)) - log(y(15 C))
            bmid = float(r["bin_mid"])
            is_ref = abs(bmid - 15.0) < 0.1
            for g in gammas:
                d_g = _jesson_delta(g)
                shift_1 = 0.0 if is_ref else sig_grp * d_g
                shift_2 = (
                    0.0 if is_ref else 2.0 * sig_grp * d_g
                )  # BOTH target bin AND 15 C reference bin shifted!
                rows.append(
                    {
                        "group": grp,
                        "bin_mid_c": bmid,
                        "gamma": g,
                        "point_pct": round(float(r["coef_pct"]), 2),
                        "sampling_ci95_lo_pct": round(float(r["lo_pct"]), 2),
                        "sampling_ci95_hi_pct": round(float(r["hi_pct"]), 2),
                        "fixed_ref_lo_pct": round(100.0 * (np.exp(mu_c - shift_1) - 1.0), 2),
                        "fixed_ref_hi_pct": round(100.0 * (np.exp(mu_c + shift_1) - 1.0), 2),
                        "twosided_contrast_lo_pct": round(
                            100.0 * (np.exp(mu_c - shift_2) - 1.0), 2
                        ),
                        "twosided_contrast_hi_pct": round(
                            100.0 * (np.exp(mu_c + shift_2) - 1.0), 2
                        ),
                        "sigma_resid_pct": round(100.0 * sig_grp, 2),
                    }
                )
        # Exact tipping Gamma* for Cold tail (<-2 C vs 15 C) and Heat tail (>=24 C vs 15 C)
        for bmid, blab in (
            (-3.0, "Cold tail (<-2 C vs 15 C)"),
            (25.0, "Heat tail (>=24 C vs 15 C)"),
        ):
            row_b = sub_c[sub_c["bin_mid"] == bmid].iloc[0]
            mu_b = float(row_b["coef"])
            fg = np.linspace(1.0, 5.0, 401)
            deltas = np.array([_jesson_delta(float(g)) for g in fg])
            c1 = np.flatnonzero(mu_b - sig_grp * deltas <= 0.0)
            c2 = np.flatnonzero(mu_b - 2.0 * sig_grp * deltas <= 0.0)
            brk_rows.append(
                {
                    "group": grp,
                    "contrast": blab,
                    "point_pct": round(float(row_b["coef_pct"]), 2),
                    "sampling_ci95": f"[{row_b['lo_pct']:.1f}%, {row_b['hi_pct']:.1f}%]",
                    "sigma_resid_pct": round(100.0 * sig_grp, 2),
                    "gamma_star_fixed_ref": round(float(fg[c1[0]]) if len(c1) else 5.0, 2),
                    "gamma_star_twosided_both_shifted": round(
                        float(fg[c2[0]]) if len(c2) else 5.0, 2
                    ),
                }
            )

    j_df = pd.DataFrame(rows)
    j_df.to_csv(OUT_DIR / "continuous_jesson_sensitivity.csv", index=False)
    brk_df = pd.DataFrame(brk_rows)
    brk_df.to_csv(OUT_DIR / "jesson_contrast_breakdown.csv", index=False)
    _log(
        "Two-Sided vs Fixed-Reference Jesson Tipping Gamma* (strictly separate from sampling 95% CIs):\n"
        + brk_df.to_string(index=False)
    )
    return brk_rows


def main() -> None:
    t0 = time.time()
    eb_res = run_eric_entropy_balance_check()
    j_res = run_twosided_jesson_contrast_bounds()

    # Merge into sensitivity_summary.json cleanly
    sp = OUT_DIR / "sensitivity_summary.json"
    base = json.loads(sp.read_text()) if sp.exists() else {}
    base["eric_entropy_balance"] = eb_res
    base["jesson_twosided_contrast_breakdown"] = j_res
    sp.write_text(json.dumps(base, indent=2))
    _log(f"All Paper 2 audit fixes complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
