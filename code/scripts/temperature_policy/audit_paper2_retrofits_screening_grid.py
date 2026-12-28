"""Deep Adversarial Audit of Paper 2:
  Part A: National ERIC Heat-Pump Retrofits (3-year timing & pre-trend placebo, gas-censoring &
          implied COP, weight concentration & 6-estimator comparison, LOTO trust jackknife,
          and PSDS co-intervention Solar/LED adjustment).
  Part B: Strictly Prospective Held-Out 2025/26 Qini Curves, Top-20% Capture & Missingness Audit.
  Part C: 631-Site Grid Simulator (site-by-site bivalent thermal vs electrical sizing with COP(T),
          31-site tier-proxy confusion matrix, selection bias vs full ERIC estate) & 161-Site CHP
          Retirement Coincidence Stress-Test (nameplate vs empirical CF vs metered CHP peak check).

Rule 4 governance: zero hospital names or ODS site codes in any output CSV or log.
Outputs saved to ``code/reports/audit_2026_12/paper2_*.csv`` and ``paper2_audit_summary.json``.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from sense_energy.config import INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "audit_2026_12"
P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
OP_CACHE = P1_DIR / "operational_audit" / "cache"
P2_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
SEED = 20261213
BOILER_EFF = 0.85
CO2_GAS = 0.183
CO2_ELEC_NOW = 0.207
CO2_ELEC_2030 = 0.050


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# PART A: National ERIC Heat-Pump Retrofit Cross-Examination (3 Years!)
# --------------------------------------------------------------------------- #


def audit_eric_retrofits() -> dict[str, Any]:
    _log("=== PART A: Adversarial Audit of National ERIC Heat-Pump Retrofits (3-Year Panel) ===")
    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/temperature_policy"))
    from run_causal_sensitivity import _crossfit_nuisances, _prepare_eric_confounders
    from run_paper2_audit_fixes import _max_and_mean_smd, entropy_balance_weights

    e23 = pd.read_parquet(INTERIM_DIR / "eric_2023_24_site.parquet")
    e24 = pd.read_parquet(INTERIM_DIR / "eric_2024_25_site.parquet")
    e25 = pd.read_parquet(INTERIM_DIR / "eric_2025_26_site.parquet")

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
    # Primary 2-year panel (2023/24 -> 2025/26), merged with 2024/25 for exact timing & pre-trend placebo!
    m = e23[keep].merge(e25[keep], on="site_code", suffixes=("_a", "_b"))
    e24_sub = e24[
        [
            "site_code",
            "elec_kwh",
            "gas_kwh",
            "gia_m2",
            "heat_pumps",
            "chp_units",
            "led_pct",
            "solar_generated_kwh",
        ]
    ].rename(
        columns={
            c: f"{c}_m"
            for c in (
                "elec_kwh",
                "gas_kwh",
                "gia_m2",
                "heat_pumps",
                "chp_units",
                "led_pct",
                "solar_generated_kwh",
            )
        }
    )
    m = m.merge(e24_sub, on="site_code", how="left")

    for c in (
        "heat_pumps",
        "chp_units",
        "gas_kwh",
        "solar_generated_kwh",
        "overheating_occurrences",
    ):
        for s in ("_a", "_b"):
            m[c + s] = m[c + s].fillna(0.0)
    for c in ("heat_pumps_m", "chp_units_m", "gas_kwh_m", "solar_generated_kwh_m"):
        m[c] = m[c].fillna(0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        m["dlog_area"] = np.log(m["gia_m2_b"] / m["gia_m2_a"])
        m["dlog_elec"] = np.log(m["elec_kwh_b"] / m["elec_kwh_a"])
        m["dlog_gas"] = np.log((m["gas_kwh_b"] + 1.0) / (m["gas_kwh_a"] + 1.0))
        m["dlog_gas_cap"] = np.clip(m["dlog_gas"], -3.0, np.log(3.0))
        m["pct_gas_arith"] = np.clip(
            (m["gas_kwh_b"] - m["gas_kwh_a"]) / np.maximum(m["gas_kwh_a"], 1.0), -1.0, 2.0
        )
        m["pct_elec_arith"] = np.clip(
            (m["elec_kwh_b"] - m["elec_kwh_a"]) / np.maximum(m["elec_kwh_a"], 1.0), -0.67, 2.0
        )
        m["d_gas_m2"] = (m["gas_kwh_b"] - m["gas_kwh_a"]) / np.maximum(m["gia_m2_a"], 1.0)
        m["d_elec_m2"] = (m["elec_kwh_b"] - m["elec_kwh_a"]) / np.maximum(m["gia_m2_a"], 1.0)
        m["dlog_total"] = np.log(
            (m["elec_kwh_b"] + m["gas_kwh_b"]) / (m["elec_kwh_a"] + m["gas_kwh_a"])
        )
        m["dlog_co2_2030"] = np.log(
            (CO2_ELEC_2030 * m["elec_kwh_b"] + CO2_GAS * m["gas_kwh_b"])
            / (CO2_ELEC_2030 * m["elec_kwh_a"] + CO2_GAS * m["gas_kwh_a"])
        )
        # Pre-period (2023/24 -> 2024/25) and Year-2 (2024/25 -> 2025/26) changes
        m["dlog_gas_23_24"] = np.clip(
            np.log((m["gas_kwh_m"] + 1.0) / (m["gas_kwh_a"] + 1.0)), -3.0, np.log(3.0)
        )
        m["dlog_elec_23_24"] = np.clip(
            np.log(m["elec_kwh_m"] / m["elec_kwh_a"]), -np.log(3.0), np.log(3.0)
        )
        m["dlog_gas_24_25"] = np.clip(
            np.log((m["gas_kwh_b"] + 1.0) / (m["gas_kwh_m"] + 1.0)), -3.0, np.log(3.0)
        )
        m["dlog_elec_24_25"] = np.clip(
            np.log(m["elec_kwh_b"] / m["elec_kwh_m"]), -np.log(3.0), np.log(3.0)
        )

        m["log_gia_a"] = np.log(np.maximum(m["gia_m2_a"], 1.0))
        m["log_elec_m2_a"] = np.log(
            np.maximum(m["elec_kwh_a"] / np.maximum(m["gia_m2_a"], 1.0), 0.1)
        )
        m["log_gas_m2_a"] = np.log(np.maximum(m["gas_kwh_a"] / np.maximum(m["gia_m2_a"], 1.0), 0.1))
        m["gas_to_elec_a"] = m["gas_kwh_a"] / np.maximum(m["elec_kwh_a"], 1.0)
        m["overheating_a"] = (m["overheating_occurrences_a"] > 0).astype(float)
        m["d_led_pp"] = m["led_pct_b"].fillna(m["led_pct_a"]) - m["led_pct_a"].fillna(
            m["led_pct_b"]
        )
        m["d_led_pp"] = m["d_led_pp"].fillna(0.0)
        m["d_solar_kwh"] = m["solar_generated_kwh_b"] - m["solar_generated_kwh_a"]
        m["added_solar"] = (m["d_solar_kwh"] > 1000.0).astype(float)
        m["added_led25"] = (m["d_led_pp"] >= 25.0).astype(float)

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
    t1, t0 = T == 1, T == 0
    X_df = _prepare_eric_confounders(hp)
    X_np = X_df.to_numpy(dtype=float)
    clusters = hp["trust_code_a"].fillna(hp["site_code"]).to_numpy()

    # 1. Cohort anatomy, censoring, co-interventions & implied COP
    tr_df = hp[t1]
    ct_df = hp[t0]
    n_new = int((tr_df["heat_pumps_a"] == 0).sum())
    n_exp = int((tr_df["heat_pumps_a"] > 0).sum())
    n_tr_trusts = int(tr_df["trust_code_a"].nunique())
    n_hit_clip_tr = int((tr_df["dlog_gas"] <= -3.0).sum())
    n_hit_clip_ct = int((ct_df["dlog_gas"] <= -3.0).sum())
    n_zero_gas_tr = int((tr_df["gas_kwh_b"] <= 100.0).sum())
    n_zero_gas_ct = int((ct_df["gas_kwh_b"] <= 100.0).sum())

    # 3-year timing breakdown of the 44 adopters
    has_24 = tr_df["elec_kwh_m"].notna() & (tr_df["elec_kwh_m"] > 1000)
    early_mask = (hp["heat_pumps_m"] > hp["heat_pumps_a"]) & t1 & hp["elec_kwh_m"].notna()
    late_mask = (
        (hp["heat_pumps_m"] <= hp["heat_pumps_a"])
        & (hp["heat_pumps_b"] > hp["heat_pumps_m"])
        & t1
        & hp["elec_kwh_m"].notna()
    )

    # Co-intervention rates
    co_int = {
        "n_treated": int(t1.sum()),
        "n_control": int(t0.sum()),
        "n_treated_trusts": n_tr_trusts,
        "n_brand_new_0_to_pos": n_new,
        "n_expansions_pos_to_more": n_exp,
        "n_treated_with_2024_25_record": int(has_24.sum()),
        "n_early_adopters_2024_25": int(early_mask.sum()),
        "n_late_adopters_2025_26": int(late_mask.sum()),
        "gas_hit_minus3_clip_treated": n_hit_clip_tr,
        "gas_hit_minus3_clip_control": n_hit_clip_ct,
        "gas_near_zero_treated": n_zero_gas_tr,
        "gas_near_zero_control": n_zero_gas_ct,
        "treated_mean_gas_to_elec_baseline": round(float(tr_df["gas_to_elec_a"].mean()), 2),
        "treated_median_gas_to_elec_baseline": round(float(tr_df["gas_to_elec_a"].median()), 2),
        "control_median_gas_to_elec_baseline": round(float(ct_df["gas_to_elec_a"].median()), 2),
        "treated_added_solar_pct": round(100.0 * float(tr_df["added_solar"].mean()), 1),
        "control_added_solar_pct": round(100.0 * float(ct_df["added_solar"].mean()), 1),
        "treated_added_led25_pct": round(100.0 * float(tr_df["added_led25"].mean()), 1),
        "control_added_led25_pct": round(100.0 * float(ct_df["added_led25"].mean()), 1),
        "treated_mean_d_led_pp": round(float(tr_df["d_led_pp"].mean()), 1),
        "control_mean_d_led_pp": round(float(ct_df["d_led_pp"].mean()), 1),
    }
    _log("Cohort Anatomy, Censoring & Co-Intervention Audit:\n" + json.dumps(co_int, indent=2))

    # 2. Weight concentration audit & 6-estimator comparison!
    w_eb_exact, _ = entropy_balance_weights(X_np[t0], X_np[t1].mean(axis=0), l2_reg=1e-4)
    w_eb_reg, _ = entropy_balance_weights(X_np[t0], X_np[t1].mean(axis=0), l2_reg=0.05)
    e_hat_g, m0_g = _crossfit_nuisances(X_df, T, hp["dlog_gas_cap"].to_numpy(), clusters)
    e_hat_e, m0_e = _crossfit_nuisances(X_df, T, hp["dlog_elec"].to_numpy(), clusters)
    e_hat_t, m0_t = _crossfit_nuisances(X_df, T, hp["dlog_total"].to_numpy(), clusters)
    e_hat_c, m0_c = _crossfit_nuisances(X_df, T, hp["dlog_co2_2030"].to_numpy(), clusters)

    # Weight diagnostics for Exact EB vs Regularized EB vs Overlap Weights (Li-Morgan-Zaslavsky)
    w_ow_tr = (1.0 - e_hat_g[t1]) / np.sum(1.0 - e_hat_g[t1])
    w_ow_ct = e_hat_g[t0] / np.sum(e_hat_g[t0])
    w_ipw_ct = np.clip(e_hat_g[t0] / (1.0 - e_hat_g[t0]), 0.0, 20.0)
    w_ipw_ct = w_ipw_ct / np.sum(w_ipw_ct)

    # 1:3 Nearest-Neighbor matching on standardized covariates (top continuous + region/type)
    mu_x, sd_x = X_np.mean(axis=0), np.where(X_np.std(axis=0) > 1e-6, X_np.std(axis=0), 1.0)
    Z = (X_np - mu_x) / sd_x
    dists = cdist(Z[t1], Z[t0], metric="euclidean")
    nn3 = np.argsort(dists, axis=1)[:, :3]
    w_nn3_ct = np.zeros(int(t0.sum()))
    for row in nn3:
        w_nn3_ct[row] += 1.0
    w_nn3_ct = w_nn3_ct / np.sum(w_nn3_ct)

    def _w_diag(name: str, w_c: np.ndarray, w_t: np.ndarray | None = None) -> dict:
        w_s = np.sort(w_c)[::-1]
        ess = float(1.0 / np.sum(w_c**2))
        if w_t is None:
            sm_m, sm_x = _max_and_mean_smd(X_np[t1], X_np[t0], w_c)
        else:
            # Weighted treated vs weighted control SMD (for Overlap Weights)
            sd = np.sqrt(0.5 * (X_np[t1].var(axis=0) + X_np[t0].var(axis=0)))
            ok = sd > 1e-6
            m1 = (X_np[t1][:, ok] * w_t[:, None]).sum(axis=0)
            m0 = (X_np[t0][:, ok] * w_c[:, None]).sum(axis=0)
            smds = np.abs(m1 - m0) / sd[ok]
            sm_m, sm_x = float(np.mean(smds)), float(np.max(smds))
        return {
            "weighting": name,
            "ctrl_ess": round(ess, 1),
            "max_ctrl_weight_pct": round(100.0 * float(w_s[0]), 2),
            "top5_ctrl_weight_pct": round(100.0 * float(w_s[:5].sum()), 2),
            "top10_ctrl_weight_pct": round(100.0 * float(w_s[:10].sum()), 2),
            "mean_smd_34": round(sm_m, 4),
            "max_smd_34": round(sm_x, 4),
        }

    w_diag_df = pd.DataFrame(
        [
            _w_diag("Unweighted", np.ones(int(t0.sum())) / int(t0.sum())),
            _w_diag("Cross-fitted IPW (ATT)", w_ipw_ct),
            _w_diag("Exact Entropy Balancing (l2=1e-4)", w_eb_exact),
            _w_diag("Regularized Entropy Balancing (l2=0.05)", w_eb_reg),
            _w_diag("Overlap Weights (ATO, Li-Morgan-Zaslavsky)", w_ow_ct, w_ow_tr),
            _w_diag("1:3 Nearest-Neighbor Matching", w_nn3_ct),
        ]
    )
    w_diag_df.to_csv(OUT_DIR / "paper2_eric_weight_diagnostics.csv", index=False)
    _log("ERIC Weight Concentration & Balance Diagnostics:\n" + w_diag_df.to_string(index=False))

    # Compare all 6 estimators + Functional Forms + Co-Intervention Control + Subgroups!
    est_rows = []
    # Also construct X + concurrent Solar & LED changes for PSDS co-intervention check
    X_co = X_df.copy()
    X_co["d_led_pp_curr"] = hp["d_led_pp"].to_numpy(dtype=float)
    X_co["added_solar_curr"] = hp["added_solar"].to_numpy(dtype=float)
    w_eb_co, _ = entropy_balance_weights(
        X_co.to_numpy()[t0], X_co.to_numpy()[t1].mean(axis=0), l2_reg=1e-3
    )

    for oc_name, col, m0_arr, is_log in (
        ("gas_dlog_cap", "dlog_gas_cap", m0_g, True),
        ("gas_arith_pct", "pct_gas_arith", None, False),
        ("elec_dlog", "dlog_elec", m0_e, True),
        ("elec_arith_pct", "pct_elec_arith", None, False),
        ("total_energy_dlog", "dlog_total", m0_t, True),
        ("co2_2030_dlog", "dlog_co2_2030", m0_c, True),
        ("gas_intensity_kwh_m2", "d_gas_m2", None, False),
        ("elec_intensity_kwh_m2", "d_elec_m2", None, False),
    ):
        Y = hp[col].to_numpy(dtype=float)
        if m0_arr is None:
            _, m0_arr = _crossfit_nuisances(X_df, T, Y, clusters)
        resid = Y - m0_arr

        def _fmt(val: float) -> float:
            if is_log:  # noqa: B023
                return round(100.0 * (np.exp(val) - 1.0), 2)
            elif "pct" in oc_name:  # noqa: B023
                return round(100.0 * val, 2)
            return round(val, 2)

        est_rows.append(
            {
                "outcome": oc_name,
                "naive_mean": _fmt(float(Y[t1].mean() - Y[t0].mean())),
                "naive_median": _fmt(float(np.median(Y[t1]) - np.median(Y[t0]))),
                "aipw": _fmt(float(np.mean(resid[t1]) - np.sum(w_ipw_ct * resid[t0]))),
                "eb_dr_exact": _fmt(float(np.mean(resid[t1]) - np.sum(w_eb_exact * resid[t0]))),
                "eb_dr_reg005": _fmt(float(np.mean(resid[t1]) - np.sum(w_eb_reg * resid[t0]))),
                "overlap_ato": _fmt(float(np.sum(w_ow_tr * Y[t1]) - np.sum(w_ow_ct * Y[t0]))),
                "nn3_match": _fmt(float(np.mean(Y[t1]) - np.sum(w_nn3_ct * Y[t0]))),
                "eb_ctrl_solar_led": _fmt(float(np.mean(Y[t1]) - np.sum(w_eb_co * Y[t0]))),
            }
        )
    est_df = pd.DataFrame(est_rows)
    est_df.to_csv(OUT_DIR / "paper2_eric_estimator_cross_exam.csv", index=False)
    _log(
        "6-Estimator + Functional-Form + Co-Intervention Matrix:\n" + est_df.to_string(index=False)
    )

    # Implied Real-World Field COP check from EB-balanced intensity changes (kWh/m2) AND total kWh!
    dg_m2 = float(
        hp.loc[t1, "d_gas_m2"].mean() - np.sum(w_eb_exact * hp.loc[t0, "d_gas_m2"].to_numpy())
    )
    de_m2 = float(
        hp.loc[t1, "d_elec_m2"].mean() - np.sum(w_eb_exact * hp.loc[t0, "d_elec_m2"].to_numpy())
    )
    # Also from % ATTs applied to treated median/mean baseline gas/elec ratio!
    gas_att_eb = float(
        np.exp(
            np.mean((hp["dlog_gas_cap"] - m0_g)[t1])
            - np.sum(w_eb_exact * (hp["dlog_gas_cap"] - m0_g)[t0])
        )
        - 1.0
    )
    elec_att_eb = float(
        np.exp(
            np.mean((hp["dlog_elec"] - m0_e)[t1])
            - np.sum(w_eb_exact * (hp["dlog_elec"] - m0_e)[t0])
        )
        - 1.0
    )
    r_ge_med = float(tr_df["gas_to_elec_a"].median())
    r_ge_mean = float(tr_df["gas_to_elec_a"].mean())  # noqa: F841
    cop_intensity = round((-dg_m2 * BOILER_EFF) / max(de_m2, 1e-6), 2) if de_m2 > 0 else np.nan
    cop_att_med = (
        round((-gas_att_eb * r_ge_med * BOILER_EFF) / max(elec_att_eb, 1e-6), 2)
        if elec_att_eb > 0
        else np.nan
    )
    cop_att_aipw_med = round((0.2912 * r_ge_med * BOILER_EFF) / 0.0865, 2)

    # 3. Leave-One-Trust-Out Jackknife on EB-DR Gas & Electricity ATT!
    tr_trusts = sorted(hp.loc[t1, "trust_code_a"].dropna().unique())
    loto_g, loto_e = [], []
    for tr_drop in tr_trusts:
        keep_m = (hp["trust_code_a"] != tr_drop).to_numpy()
        Tk = T[keep_m]
        t1k, t0k = Tk == 1, Tk == 0
        Xk = X_np[keep_m]
        wk, _ = entropy_balance_weights(Xk[t0k], Xk[t1k].mean(axis=0), l2_reg=1e-3)
        rg = (hp["dlog_gas_cap"].to_numpy() - m0_g)[keep_m]
        re = (hp["dlog_elec"].to_numpy() - m0_e)[keep_m]
        loto_g.append(100.0 * (np.exp(float(np.mean(rg[t1k]) - np.sum(wk * rg[t0k]))) - 1.0))
        loto_e.append(100.0 * (np.exp(float(np.mean(re[t1k]) - np.sum(wk * re[t0k]))) - 1.0))

    # 4. 3-Year Timing Decomposition & EXACT Pre-Treatment Parallel-Trends Placebo!
    timing_rows = []
    ctrl_24 = (
        t0
        & hp["elec_kwh_m"].notna().to_numpy()
        & (hp["elec_kwh_m"] > 1000).to_numpy()
        & (hp["gas_kwh_m"] > 1000).to_numpy()
    )
    for label, tr_mask, gas_col, elec_col in (
        (
            "PRE-TREND PLACEBO: 2025/26 Late Adopters in 2023/24->2024/25 (before HP!)",
            late_mask.to_numpy(),
            "dlog_gas_23_24",
            "dlog_elec_23_24",
        ),
        (
            "POST-ADOPTION: 2025/26 Late Adopters in 2024/25->2025/26 (adoption yr)",
            late_mask.to_numpy(),
            "dlog_gas_24_25",
            "dlog_elec_24_25",
        ),
        (
            "EARLY COHORT Yr1: 2024/25 Adopters in 2023/24->2024/25 (adoption yr)",
            early_mask.to_numpy(),
            "dlog_gas_23_24",
            "dlog_elec_23_24",
        ),
        (
            "EARLY COHORT Yr2: 2024/25 Adopters in 2024/25->2025/26 (persistence)",
            early_mask.to_numpy(),
            "dlog_gas_24_25",
            "dlog_elec_24_25",
        ),
        (
            "EARLY COHORT 2-yr cumulative (2023/24->2025/26)",
            early_mask.to_numpy(),
            "dlog_gas_cap",
            "dlog_elec",
        ),
        (
            "SUBGROUP: Brand-New HP Adopters (0 -> >0, 2023/24->2025/26)",
            (t1 & (hp["heat_pumps_a"] == 0).to_numpy()),
            "dlog_gas_cap",
            "dlog_elec",
        ),
        (
            "SUBGROUP: HP Expansions (>0 -> more, 2023/24->2025/26)",
            (t1 & (hp["heat_pumps_a"] > 0).to_numpy()),
            "dlog_gas_cap",
            "dlog_elec",
        ),
    ):
        ok_t = tr_mask & hp[gas_col].notna().to_numpy() & hp[elec_col].notna().to_numpy()
        ok_c = (
            (ctrl_24 if "23_24" in gas_col or "24_25" in gas_col else t0)
            & hp[gas_col].notna().to_numpy()
            & hp[elec_col].notna().to_numpy()
        )
        if ok_t.sum() < 5:
            continue
        w_sub, _ = entropy_balance_weights(X_np[ok_c], X_np[ok_t].mean(axis=0), l2_reg=1e-2)
        yg = hp[gas_col].to_numpy(dtype=float)
        ye = hp[elec_col].to_numpy(dtype=float)
        att_g_eb = 100.0 * (np.exp(float(np.mean(yg[ok_t]) - np.sum(w_sub * yg[ok_c]))) - 1.0)
        att_e_eb = 100.0 * (np.exp(float(np.mean(ye[ok_t]) - np.sum(w_sub * ye[ok_c]))) - 1.0)
        att_g_raw = 100.0 * (np.exp(float(np.mean(yg[ok_t]) - np.mean(yg[ok_c]))) - 1.0)
        att_e_raw = 100.0 * (np.exp(float(np.mean(ye[ok_t]) - np.mean(ye[ok_c]))) - 1.0)
        # Quick SE via bootstrap on sites in ok_t / ok_c
        rng = np.random.default_rng(SEED)
        bg, be = [], []
        idx_t, idx_c = np.flatnonzero(ok_t), np.flatnonzero(ok_c)
        for _ in range(400):
            st = rng.choice(idx_t, size=len(idx_t), replace=True)
            sc = rng.choice(idx_c, size=len(idx_c), replace=True)
            bg.append(100.0 * (np.exp(float(np.mean(yg[st]) - np.mean(yg[sc]))) - 1.0))
            be.append(100.0 * (np.exp(float(np.mean(ye[st]) - np.mean(ye[sc]))) - 1.0))
        timing_rows.append(
            {
                "cohort_check": label,
                "n_treated": int(ok_t.sum()),
                "n_control": int(ok_c.sum()),
                "gas_raw_pct": round(att_g_raw, 2),
                "gas_eb_pct": round(att_g_eb, 2),
                "gas_raw_ci95": f"[{np.quantile(bg, 0.025):.1f}, {np.quantile(bg, 0.975):.1f}]",
                "elec_raw_pct": round(att_e_raw, 2),
                "elec_eb_pct": round(att_e_eb, 2),
                "elec_raw_ci95": f"[{np.quantile(be, 0.025):.1f}, {np.quantile(be, 0.975):.1f}]",
            }
        )
    tim_df = pd.DataFrame(timing_rows)
    tim_df.to_csv(OUT_DIR / "paper2_eric_timing_and_pretrend_placebo.csv", index=False)
    _log("3-Year Timing & Pre-Treatment Parallel-Trends Placebo:\n" + tim_df.to_string(index=False))

    # Aggregate total kWh-weighted change across treated vs EB-weighted controls & quantiles of treated % changes
    tot_gas_tr_chg = 100.0 * (
        float(tr_df["gas_kwh_b"].sum()) / float(tr_df["gas_kwh_a"].sum()) - 1.0
    )
    tot_elec_tr_chg = 100.0 * (
        float(tr_df["elec_kwh_b"].sum()) / float(tr_df["elec_kwh_a"].sum()) - 1.0
    )
    tot_gas_ct_chg = 100.0 * (
        float(ct_df["gas_kwh_b"].sum()) / float(ct_df["gas_kwh_a"].sum()) - 1.0
    )
    tot_elec_ct_chg = 100.0 * (
        float(ct_df["elec_kwh_b"].sum()) / float(ct_df["elec_kwh_a"].sum()) - 1.0
    )
    tr_gas_qs = [
        round(100.0 * float(q), 1)
        for q in np.quantile(tr_df["pct_gas_arith"], [0.10, 0.25, 0.50, 0.75, 0.90])
    ]
    tr_elec_qs = [
        round(100.0 * float(q), 1)
        for q in np.quantile(tr_df["pct_elec_arith"], [0.10, 0.25, 0.50, 0.75, 0.90])
    ]
    _log(
        f"Treated Gas %Δ quantiles [p10,p25,p50,p75,p90] = {tr_gas_qs}; Elec = {tr_elec_qs}\n"
        f"Aggregate kWh-weighted Δ: Treated Gas {tot_gas_tr_chg:+.1f}% vs Ctrl {tot_gas_ct_chg:+.1f}% "
        f"(DiD {tot_gas_tr_chg - tot_gas_ct_chg:+.1f}%); Treated Elec {tot_elec_tr_chg:+.1f}% vs Ctrl {tot_elec_ct_chg:+.1f}% "
        f"(DiD {tot_elec_tr_chg - tot_elec_ct_chg:+.1f}%)"
    )

    return {
        "cohort_anatomy": co_int,
        "treated_gas_pct_quantiles_p10_p90": tr_gas_qs,
        "treated_elec_pct_quantiles_p10_p90": tr_elec_qs,
        "aggregate_kwh_did": {
            "treated_gas_pct": round(tot_gas_tr_chg, 2),
            "control_gas_pct": round(tot_gas_ct_chg, 2),
            "gas_did_pct": round(tot_gas_tr_chg - tot_gas_ct_chg, 2),
            "treated_elec_pct": round(tot_elec_tr_chg, 2),
            "control_elec_pct": round(tot_elec_ct_chg, 2),
            "elec_did_pct": round(tot_elec_tr_chg - tot_elec_ct_chg, 2),
        },
        "implied_cop": {
            "from_eb_intensity_kwh_m2": cop_intensity,
            "eb_d_gas_m2": round(dg_m2, 2),
            "eb_d_elec_m2": round(de_m2, 2),
            "from_eb_att_and_median_ge_ratio": cop_att_med,
            "from_aipw_att_and_median_ge_ratio": cop_att_aipw_med,
        },
        "loto_trust_jackknife": {
            "n_adopting_trusts": len(tr_trusts),
            "gas_eb_dr_min_max_pct": [round(float(min(loto_g)), 2), round(float(max(loto_g)), 2)],
            "elec_eb_dr_min_max_pct": [round(float(min(loto_e)), 2), round(float(max(loto_e)), 2)],
        },
    }


# --------------------------------------------------------------------------- #
# PART B: Strictly Prospective Held-Out 2025/26 Qini & Top-k Capture Audit
# --------------------------------------------------------------------------- #


def audit_prospective_qini() -> pd.DataFrame:
    _log("=== PART B: Strictly Prospective Held-Out 2025/26 Qini & Top-20% Capture Audit ===")
    meta = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")
    noc_sites = set(meta[meta["site_group"] != "on-site CHP"].index)
    esd = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv",
        parse_dates=["date"],
    )
    esd["uplift"] = 100.0 * (esd["kw"] / np.maximum(esd["ref_kw"], 1e-6) - 1.0)
    esd = esd[esd["site_code"].isin(noc_sites) & esd["uplift"].between(-100.0, 200.0)].copy()

    sl_arx = pd.read_csv(P1_DIR / "parsimonious" / "explainable_site_slopes.csv").set_index(
        "site_code"
    )
    dec = pd.read_parquet(INTERIM_DIR / "dec_sites.parquet").set_index("site_code")
    p_all = pd.concat(
        [
            pd.read_parquet(OP_CACHE / f"{m}_prospective.parquet")
            for m in ("chronos2", "t0gamma", "timestral")
        ],
        ignore_index=True,
    )
    p_all = p_all[p_all["site_code"].isin(noc_sites)].copy()
    grid = (
        p_all.groupby(["model", "protocol", "site_code", "local_date", "delta_t"])["point"]
        .mean()
        .unstack("delta_t")
    )
    rel = 100.0 * grid.sub(grid[0.0], axis=0).div(grid[0.0].clip(lower=1e-6), axis=0)

    def _qini_metrics(score: np.ndarray, y: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(score) & np.isfinite(y)
        s, t = score[ok], y[ok]
        n = len(t)
        # Qini area above random: sum_{k=1..n} [ cumsum(t_sorted)[k-1] - (k/n)*sum(t) ] / n
        order = np.argsort(-s)
        t_ord = t[order]
        cum = np.cumsum(t_ord)
        rand = np.arange(1, n + 1) * (t.sum() / n)
        qini_area = float(np.mean(cum - rand))
        # Oracle Qini
        t_or = np.sort(t)[::-1]
        or_area = float(np.mean(np.cumsum(t_or) - rand))
        # Top-20% and Top-30% mean surge captured vs random & oracle
        k20 = max(1, int(round(0.20 * n)))
        k30 = max(1, int(round(0.30 * n)))
        top20_actual_set = set(np.argsort(-t)[:k20])
        top20_pred_set = set(order[:k20])
        prec20 = len(top20_actual_set & top20_pred_set) / k20
        return {
            "n_sites": n,
            "qini_pct_of_oracle": round(100.0 * qini_area / max(or_area, 1e-9), 1),
            "top20_mean_surge_pct": round(float(t_ord[:k20].mean()), 2),
            "oracle_top20_mean_pct": round(float(t_or[:k20].mean()), 2),
            "random_mean_surge_pct": round(float(t.mean()), 2),
            "top20_precision": round(100.0 * prec20, 1),
            "top30_mean_surge_pct": round(float(t_ord[:k30].mean()), 2),
        }

    rows = []
    for etype, proto_a, proto_b, arx_col, slope_fn in (
        (
            "heatwave",
            "protoA_pre_heatwave",
            "protoB_summer2024",
            "heat_slope_pct_per_c",
            lambda df_r: (df_r[16.0] - df_r[4.0]) / 12.0,
        ),
        (
            "cold spell",
            "protoA_pre_coldspell",
            "protoB_winter24_25",
            "cold_slope_pct_per_c",
            lambda df_r: 0.5 * (df_r[-14.0] / 14.0 + df_r[-18.0] / 18.0),
        ),
    ):
        hist = (
            esd[(esd["type"] == etype) & (esd["date"] < "2025-06-01")]
            .groupby("site_code")["uplift"]
            .mean()
        )
        fut = (
            esd[(esd["type"] == etype) & (esd["date"] >= "2025-06-01")]
            .groupby("site_code")["uplift"]
            .mean()
        )
        common = fut.index.intersection(hist.index)
        y = fut.loc[common].to_numpy()
        _log(
            f"[{etype}] Non-CHP sites={len(noc_sites)}, w/ pre-2025 events={len(hist)}, "
            f"w/ 2025/26 events={len(fut)}, overlap={len(common)}"
        )

        # DEC score (dec_ac_share for heatwave, dec_electric_heating_share for cold spell)
        if etype == "heatwave":
            dec_s = dec["dec_ac_share"].reindex(common).fillna(0.0).to_numpy(dtype=float)
        else:
            dec_s = (
                dec["dec_electric_heating_share"].reindex(common).fillna(0.0).to_numpy(dtype=float)
            )

        cands = [
            ("Oracle (actual 2025/26 surge)", y),
            ("Earlier metered event history (<2025-06-01)", hist.loc[common].to_numpy()),
            ("Debiased 2-hinge linear (<2025-06-01)", sl_arx[arx_col].reindex(common).to_numpy()),
            ("DEC register (AC / elec share)", dec_s),
        ]
        for m_name in ("chronos2", "t0gamma", "timestral"):
            for p_code, p_lbl in (
                (proto_a, "3 pre-season probes"),
                (proto_b, "3 prior-season probes"),
            ):
                sl_s = (
                    slope_fn(rel.loc[(m_name, p_code)])
                    .groupby("site_code")
                    .mean()
                    .reindex(common)
                    .to_numpy()
                )
                cands.append((f"{m_name} ({p_lbl})", sl_s))

        for cname, sc_arr in cands:
            rows.append({"event_type": etype, "rule": cname, **_qini_metrics(sc_arr, y)})

    qdf = pd.DataFrame(rows)
    qdf.to_csv(OUT_DIR / "paper2_prospective_qini_audit.csv", index=False)
    _log(
        "Strictly Prospective Held-Out 2025/26 Qini & Top-20% Capture:\n"
        + qdf.to_string(index=False)
    )
    return qdf


# --------------------------------------------------------------------------- #
# PART C: 631-Site Grid Simulator & 161-Site CHP Retirement Physical Audit
# --------------------------------------------------------------------------- #


def audit_grid_and_chp() -> dict[str, Any]:
    _log("=== PART C: Physical Stress-Test of 631-Site Grid Simulator & 161-Site CHP Audit ===")
    eng = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "estates" / "heat_pump_headroom_england.csv"
    )
    dw = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "design_winter" / "design_sites.csv")
    er25 = pd.read_parquet(INTERIM_DIR / "eric_2025_26_site.parquet")

    # 1. Selection bias check: 631 headroom sites vs full ERIC 2025/26 non-CHP gas sites
    er_nonchp = er25[
        (er25["chp_units"].fillna(0) == 0)
        & (er25["gas_kwh"].fillna(0) > 1000)
        & (er25["gia_m2"].fillna(0) > 50)
    ]
    in_631 = er_nonchp["site_code"].isin(set(eng["site_code"]))
    sel_check = {
        "n_eric_nonchp_gas": int(len(er_nonchp)),
        "n_in_631_sample": int(in_631.sum()),
        "median_gia_in631_vs_excluded": [
            round(float(er_nonchp.loc[in_631, "gia_m2"].median()), 0),
            round(float(er_nonchp.loc[~in_631, "gia_m2"].median()), 0),
        ],
        "median_elec_gwh_in631_vs_excluded": [
            round(float(er_nonchp.loc[in_631, "elec_kwh"].median()) / 1e6, 3),
            round(float(er_nonchp.loc[~in_631, "elec_kwh"].median()) / 1e6, 3),
        ],
        "share_total_nonchp_gas_covered_by_631_pct": round(
            100.0
            * float(er_nonchp.loc[in_631, "gas_kwh"].sum())
            / float(er_nonchp["gas_kwh"].sum()),
            1,
        ),
    }

    # 2. Confusion matrix of the 31-site scalar excess_util tier proxy!
    dw_over = dw[dw["util_hp_design"] > 1.0].copy()
    dw_over["excess_util"] = dw_over["util_hp_design"] - 1.0
    bat_cut = float(
        dw_over.loc[dw_over["store_class_design"].str.contains("battery"), "excess_util"].max()
    )
    thm_cut = float(
        dw_over.loc[dw_over["store_class_design"].str.contains("thermal"), "excess_util"].max()
    )
    pred_tier = np.select(
        [
            dw["util_hp_design"] <= 1.0,
            (dw["util_hp_design"] - 1.0) <= bat_cut,
            (dw["util_hp_design"] - 1.0) <= thm_cut,
        ],
        ["within", "battery", "thermal"],
        default="upgrade",
    )
    true_tier = np.where(
        dw["util_hp_design"] <= 1.0,
        "within",
        np.where(
            dw["store_class_design"].str.contains("battery"),
            "battery",
            np.where(dw["store_class_design"].str.contains("thermal"), "thermal", "upgrade"),
        ),
    )
    conf_mat = pd.crosstab(
        pd.Series(true_tier, name="true_halfhourly"), pd.Series(pred_tier, name="scalar_proxy")
    )
    proxy_acc = round(100.0 * float((pred_tier == true_tier).mean()), 1)
    _log(f"31-Site Scalar Tier Proxy Accuracy = {proxy_acc}%:\n" + conf_mat.to_string())

    # 3. Site-by-site Bivalent Heat-Duration Audit (Thermal vs Electrical sizing + COP(T) + Cold Winter!)
    hourly = pd.read_parquet(
        INTERIM_DIR / "weather_reanalysis.parquet", columns=["site_code", "datetime", "t2m"]
    )
    h23 = hourly[
        (hourly["datetime"] >= pd.Timestamp("2023-04-01", tz="UTC"))
        & (hourly["datetime"] < pd.Timestamp("2024-04-01", tz="UTC"))
    ].copy()
    h23["t_c"] = h23["t2m"] - 273.15

    # Compare: (a) Pooled 2023/24 (original), (b) Site-by-site 2023/24 (thermal cap),
    # (c) Site-by-site 2023/24 (electrical cap with COP(T)!), (d) Site-by-site 1-in-20 cold winter (-3 C extreme cold shift)!
    biv_rows = []
    for winter_lbl, t_shift in (
        ("Mild 2023/24 winter (actual)", 0.0),
        ("Cold 1-in-20 proxy (-2.5 C winter shift)", -2.5),
    ):
        # Compute per-site thermal load & electrical load (thermal / COP(T))
        t_adj = h23["t_c"].to_numpy() + np.where(h23["t_c"].to_numpy() < 10.0, t_shift, 0.0)
        hdh = np.maximum(15.5 - t_adj, 0.0)
        cop = np.clip(
            2.1 + 0.08 * t_adj, 1.7, 4.0
        )  # realistic ASHP COP(T): 1.9 at -2.5 C, 2.5 at +5 C, 3.3 at +15 C
        tmp = pd.DataFrame({"site_code": h23["site_code"].to_numpy(), "hdh": hdh, "cop": cop})
        s_mean_hdh = tmp.groupby("site_code")["hdh"].transform("mean").clip(lower=0.1)
        tmp["th"] = 0.20 + 0.80 * (tmp["hdh"] / s_mean_hdh)
        tmp["el"] = tmp["th"] / tmp["cop"]
        # Site-specific 99.9th percentile thermal and electrical peaks!
        s_pk_th = tmp.groupby("site_code")["th"].transform(lambda x: np.quantile(x, 0.999))
        s_pk_el = tmp.groupby("site_code")["el"].transform(lambda x: np.quantile(x, 0.999))
        for f_cap in (0.50, 0.60, 0.70, 0.80, 1.00):
            # Case 1: HP sized to f_cap of site's PEAK THERMAL load
            th_served = np.minimum(tmp["th"], f_cap * s_pk_th)
            gas_disp_th = float(th_served.sum() / tmp["th"].sum())
            # Case 2: HP capped at f_cap of site's PEAK ELECTRICAL load (grid-headroom cap! At -3 C COP is low so thermal output is even smaller!)
            el_cap = f_cap * s_pk_el
            th_served_elcap = np.minimum(tmp["th"], el_cap * tmp["cop"])
            gas_disp_el = float(th_served_elcap.sum() / tmp["th"].sum())
            biv_rows.append(
                {
                    "winter_climate": winter_lbl,
                    "f_cap_pct": int(round(100 * f_cap)),
                    "site_by_site_gas_displaced_thermal_cap_pct": round(100.0 * gas_disp_th, 1),
                    "site_by_site_gas_displaced_elec_cap_with_copT_pct": round(
                        100.0 * gas_disp_el, 1
                    ),
                }
            )
    biv_df = pd.DataFrame(biv_rows)
    biv_df.to_csv(OUT_DIR / "paper2_bivalent_cop_audit.csv", index=False)
    _log(
        "Site-by-Site Bivalent Curve (Thermal Cap vs Electrical Cap with COP(T)):\n"
        + biv_df.to_string(index=False)
    )

    # 4. CHP Retirement Coincidence Stress-Test (161 ERIC sites + 12 half-hourly metered CHP sites!)
    chp = er25[er25["chp_units"].fillna(0) > 0].copy()
    cv = chp[
        (chp["capacity_kva"] > 0) & (chp["max_demand_kw"] > 0) & (chp["chp_elec_kw"].fillna(0) > 0)
    ].copy()
    cv["cap_kw"] = cv["capacity_kva"] * 0.988
    # Actual empirical mean CHP capacity factor = annual kWh / (8760 * rated kW), clipped to [0, 1]
    cv["chp_cf"] = np.clip(
        cv["chp_elec_output_kwh"].fillna(0.0) / np.maximum(8760.0 * cv["chp_elec_kw"], 1.0),
        0.0,
        1.0,
    )
    # Also check sites with zero reported CHP electricity output!
    n_zero_out = int((cv["chp_elec_output_kwh"].fillna(0.0) <= 0.0).sum())

    chp_rows = []
    for mode_lbl, added_kw in (
        ("0% coincidence (annual peak already occurred during CHP trip)", np.zeros(len(cv))),
        ("50% nameplate coincidence", 0.50 * cv["chp_elec_kw"].to_numpy()),
        (
            "Empirical annual mean CHP capacity factor (chp_kwh / 8760)",
            (cv["chp_cf"] * cv["chp_elec_kw"]).to_numpy(),
        ),
        (
            "100% nameplate coincidence (worst-case upper bound in original table)",
            cv["chp_elec_kw"].to_numpy(),
        ),
    ):
        u_new = (cv["max_demand_kw"].to_numpy() + added_kw) / cv["cap_kw"].to_numpy()
        ex_mw = (
            float(
                np.maximum(
                    cv["max_demand_kw"].to_numpy() + added_kw - cv["cap_kw"].to_numpy(), 0.0
                ).sum()
            )
            / 1e3
        )
        chp_rows.append(
            {
                "coincidence_assumption": mode_lbl,
                "n_chp_sites_valid": int(len(cv)),
                "sites_over_cap": int((u_new > 1.0).sum()),
                "pct_over_cap": round(100.0 * float((u_new > 1.0).mean()), 1),
                "median_util": round(float(np.median(u_new)), 3),
                "grid_shortfall_mw": round(ex_mw, 1),
            }
        )
    chp_df = pd.DataFrame(chp_rows)
    chp_df.to_csv(OUT_DIR / "paper2_chp_coincidence_audit.csv", index=False)
    _log(
        f"CHP Empirical Capacity Factor: median={cv['chp_cf'].median():.2f}, mean={cv['chp_cf'].mean():.2f}, "
        f"zero-output sites={n_zero_out}/{len(cv)}\n" + chp_df.to_string(index=False)
    )

    # Check our 12 half-hourly metered CHP sites directly: how spiky is their peak grid import (p99.9 / p50)?
    # If p99.9 / p50 is huge (>2x), annual peak grid import ALREADY reflects CHP trip events!
    w_raw = pd.read_parquet(PROCESSED_DIR / "elec" / "site" / "wide_raw.parquet") * 2.0
    meta91 = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")
    chp12 = [s for s in meta91.index[meta91["site_group"] == "on-site CHP"] if s in w_raw.columns]
    noc79 = [s for s in meta91.index[meta91["site_group"] != "on-site CHP"] if s in w_raw.columns]
    ratios_chp = [float(w_raw[s].quantile(0.999) / max(w_raw[s].median(), 1.0)) for s in chp12]
    ratios_noc = [float(w_raw[s].quantile(0.999) / max(w_raw[s].median(), 1.0)) for s in noc79]
    # Also check how often CHP grid import jumps > +40% above its rolling 7-day median (signature of CHP trip!)
    trip_shares = []
    for s in chp12:
        ser = w_raw[s].dropna()
        med7 = ser.rolling(336, min_periods=48, center=True).median()
        trip_shares.append(float((ser > 1.40 * med7).mean()))

    return {
        "selection_bias_631_vs_eric": sel_check,
        "scalar_tier_proxy_31sites_accuracy_pct": proxy_acc,
        "scalar_tier_confusion": conf_mat.to_dict(),
        "chp_empirical_cf_median": round(float(cv["chp_cf"].median()), 3),
        "chp_empirical_cf_mean": round(float(cv["chp_cf"].mean()), 3),
        "chp_zero_output_sites": n_zero_out,
        "metered_chp12_p999_over_p50_median": round(float(np.median(ratios_chp)), 2),
        "metered_noc79_p999_over_p50_median": round(float(np.median(ratios_noc)), 2),
        "metered_chp12_trip_spike_gt40pct_median_share_pct": round(
            100.0 * float(np.median(trip_shares)), 2
        ),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_a = audit_eric_retrofits()
    _ = audit_prospective_qini()
    res_c = audit_grid_and_chp()
    (OUT_DIR / "paper2_audit_summary.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 1),
                "part_a_eric_retrofits": res_a,
                "part_c_grid_and_chp": res_c,
            },
            indent=2,
        )
    )
    _log(f"Paper 2 Full Adversarial Audit complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
