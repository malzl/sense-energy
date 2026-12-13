"""Step 4: Cross-Link Paper 1 <-> Paper 2.

1. Out-of-Sample Unseen 2025/26 Extreme-Event Surge Prediction Benchmark:
   Predicts each non-CHP site's unseen 2025/26 Met Office heatwave surge (%) and 2025/26 UKHSA
   cold-spell surge (%) strictly out-of-sample BEFORE the event hits, comparing:
     - Zero-shot TSFM counterfactual probes (T0-gamma, Timestral, Chronos-2: 6w context, zero metadata)
     - Calibrated Causal Forest CATE (observables only; observables + pre-2025 diurnal signature)
     - Historical pre-2025 site extreme-event reaction (site past event history)
     - DEC AC/heating registers & ERIC building size/age
     - Leave-one-site-out NHS regional mean
     - Supervised LightGBM + IFS counterfactual probe (2-year site-ID comparator)

2. Unified Policy Targeting Benchmark (Qini / RATE / AUTOC with 1,000 site-cluster bootstraps):
   Extends Phase 2B's capital-allocation policy curves by adding the Zero-Shot TSFM Counterfactual
   Probes (T0-gamma, Timestral, Chronos-2) alongside Causal Forest, R-learner, DEC, ERIC, NHS region,
   and Oracle — testing whether a 6-week zero-shot TSFM probe beats static building registers AND
   approaches/complements Causal ML for targeting summer peak-cooling and warm-night BMS retrofits!

3. Patches Pillar 1/2 exact heat-sign shares in causal_policy/summary.json ('rises with heat' / 'falls with heat').
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sense_energy.config import PROJECT_ROOT

P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
P2_DIR = PROJECT_ROOT / "code" / "reports" / "causal_policy"
SEED = 20261202


def _toc_and_qini(
    scores: np.ndarray, true_gain: np.ndarray, weights: np.ndarray, fracs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    order = np.argsort(-scores)
    g = true_gain[order]
    w = weights[order]
    w_tot = float(w.sum())
    mean_g = float(np.sum(w * g) / max(w_tot, 1e-12))
    cum_w = np.cumsum(w) / max(w_tot, 1e-12)
    cum_wg = np.cumsum(w * g) / max(w_tot, 1e-12)
    toc_vals, qini_vals = [], []
    for q in fracs:
        idx = min(max(int(np.searchsorted(cum_w, q, side="left")), 0), len(g) - 1)
        toc = float(cum_wg[idx] / max(cum_w[idx], 1e-12)) - mean_g
        toc_vals.append(toc)
        qini_vals.append(float(q) * toc)
    toc_arr, qini_arr = np.asarray(toc_vals), np.asarray(qini_vals)
    return (
        toc_arr,
        qini_arr,
        float(np.trapezoid(toc_arr, fracs)),
        float(np.trapezoid(qini_arr, fracs)),
    )


def _oof_linear_r2(pred: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict[str, float]:
    """5-fold out-of-sample calibrated RMSE, MAE, R2, Pearson r, Spearman rho across sites."""
    ok = np.isfinite(pred) & np.isfinite(y)
    p, t = pred[ok], y[ok]
    n = len(p)
    if n < 10:
        return {
            "n_sites": n,
            "pearson_r": np.nan,
            "spearman_rho": np.nan,
            "oof_r2": np.nan,
            "oof_mae_pct": np.nan,
        }
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    oof_hat = np.empty(n)
    for k in range(n_splits):
        te = perm[k::n_splits]
        tr = np.setdiff1d(perm, te)
        if np.std(p[tr]) < 1e-8:
            oof_hat[te] = float(np.mean(t[tr]))
        else:
            b1, b0 = np.polyfit(p[tr], t[tr], 1)
            oof_hat[te] = b0 + b1 * p[te]
    ss_res = float(np.sum((t - oof_hat) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return {
        "n_sites": int(n),
        "pearson_r": round(float(np.corrcoef(p, t)[0, 1]), 3) if np.std(p) > 1e-8 else 0.0,
        "spearman_rho": round(float(spearmanr(p, t).statistic), 3) if np.std(p) > 1e-8 else 0.0,
        "oof_r2": round(1.0 - ss_res / max(ss_tot, 1e-9), 3),
        "oof_mae_pct": round(float(np.mean(np.abs(t - oof_hat))), 2),
        "oof_rmse_pct": round(float(np.sqrt(np.mean((t - oof_hat) ** 2))), 2),
    }


def run_unseen_event_benchmark() -> pd.DataFrame:
    esd = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv")
    esd["date"] = pd.to_datetime(esd["date"])
    esd["uplift_pct"] = 100.0 * (esd["kw"] / np.maximum(esd["ref_kw"], 1e-6) - 1.0)
    # Trim extreme meter glitches (> +/- 150%) while keeping real surges
    esd = esd[esd["uplift_pct"].between(-100.0, 200.0)].copy()

    pre = esd[esd["date"] < pd.Timestamp("2025-06-01")]
    post = esd[esd["date"] >= pd.Timestamp("2025-06-01")]

    meta = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")
    noc_sites = set(meta[meta["site_group"] != "on-site CHP"].index)

    cf_slopes = pd.read_csv(P1_DIR / "counterfactual_site_slopes.csv")
    cate = pd.read_csv(P2_DIR / "multi_outcome_cate.csv")
    hf = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "heat_drivers" / "site_features.csv"
    ).set_index("site_code")

    rows: list[dict[str, Any]] = []
    for etype, target_label, cf_col, cate_out, dec_col in (
        (
            "heatwave",
            "2025/26 Heatwave Surge (%)",
            "cf_heat_slope_warmctx_pct",
            "daily_heat",
            "dec_ac_share",
        ),
        (
            "cold spell",
            "2025/26 Cold-Spell Surge (%)",
            "cf_cold_slope_coolctx_pct",
            "cold_electrification",
            "dec_electric_heating_share",
        ),
    ):
        y_post = (
            post[(post["type"] == etype) & (post["site_code"].isin(noc_sites))]
            .groupby("site_code")["uplift_pct"]
            .mean()
            .rename("y_post")
        )
        y_pre = (
            pre[(pre["type"] == etype) & (pre["site_code"].isin(noc_sites))]
            .groupby("site_code")["uplift_pct"]
            .mean()
            .rename("y_pre")
        )
        df = y_post.to_frame()
        df["y_pre"] = y_pre.reindex(df.index)
        df["region"] = hf["region"].reindex(df.index).fillna("Unknown")
        df["dec_val"] = pd.to_numeric(hf[dec_col].reindex(df.index), errors="coerce")
        df["log_mean_kw"] = np.log(np.maximum(meta["mean_kw"].reindex(df.index), 1.0))

        # Leave-one-site-out regional mean
        reg_pred = np.zeros(len(df))
        for i, sc in enumerate(df.index):
            r = df["region"].iloc[i]
            oth = df["y_post"][(df.index != sc) & (df["region"] == r)]
            reg_pred[i] = (
                float(oth.mean()) if len(oth) else float(df["y_post"][df.index != sc].mean())
            )
        df["region_loocv"] = reg_pred

        # Add TSFM & LightGBM counterfactual slopes
        for m in ("t0gamma", "timestral", "chronos2", "lightgbm_ifs", "lightgbm_ifs_heat"):
            sub_m = cf_slopes[cf_slopes["model"] == m].set_index("site_code")[cf_col]
            df[f"cf_{m}"] = sub_m.reindex(df.index)

        # Add Causal Forest & R-learner CATEs (clean unshifted OOF predictions!)
        for fs, tag_cf, tag_rl in (
            ("observables", "cf_cate_obs", "rl_cate_obs"),
            ("observables + pre2025_sig", "cf_cate_sig", "rl_cate_sig"),
        ):
            sub_c = cate[(cate["outcome"] == cate_out) & (cate["feature_set"] == fs)].set_index(
                "site_code"
            )
            df[tag_cf] = sub_c["tau_cf_raw"].reindex(df.index)
            df[tag_rl] = sub_c["tau_rlearner"].reindex(df.index)

        predictors = [
            ("Zero-shot T0-gamma probe (6w context)", "cf_t0gamma"),
            ("Zero-shot Timestral probe (6w context)", "cf_timestral"),
            ("Zero-shot Chronos-2 probe (6w context)", "cf_chronos2"),
            ("Causal Forest (obs + pre-2025 sig)", "cf_cate_sig"),
            ("R-learner (obs + pre-2025 sig)", "rl_cate_sig"),
            ("Causal Forest (observables only)", "cf_cate_obs"),
            ("Site historical pre-2025 events", "y_pre"),
            ("DEC register (AC / elec heat share)", "dec_val"),
            ("ERIC site size (log mean kW)", "log_mean_kw"),
            ("NHS regional mean (LOOCV)", "region_loocv"),
            ("Supervised LightGBM + IFS (2y site ID)", "cf_lightgbm_ifs"),
        ]
        for pname, col in predictors:
            mres = _oof_linear_r2(df[col].to_numpy(dtype=float), df["y_post"].to_numpy(dtype=float))
            rows.append({"event_type": etype, "target": target_label, "predictor": pname, **mres})

    out = pd.DataFrame(rows)
    out.to_csv(P1_DIR / "unseen_event_prediction_benchmark.csv", index=False)
    out.to_csv(P2_DIR / "unseen_event_prediction_benchmark.csv", index=False)
    print("=== UNSEEN 2025/26 EXTREME-EVENT SURGE PREDICTION BENCHMARK (Non-CHP) ===")
    print(out.to_string(index=False))
    return out


def run_unified_targeting_with_tsfm() -> pd.DataFrame:
    """Policy Targeting Qini / RATE / AUTOC across Causal ML + Zero-Shot TSFM Probes using canonical
    site-specific-controlled ground-truth slopes (heat_drivers/site_features.csv)."""
    fracs = np.linspace(0.10, 1.00, 10)
    n_boot = 1000
    rng = np.random.default_rng(SEED)

    cate = pd.read_csv(P2_DIR / "multi_outcome_cate.csv")
    cf_slopes = pd.read_csv(P1_DIR / "counterfactual_site_slopes.csv")
    hf = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "heat_drivers" / "site_features.csv"
    ).set_index("site_code")

    # Also build clean multi-outcome summary evaluated against canonical site-specific-controlled FE slopes
    from sense_energy.analysis import heat_causal_ml as hcml

    clean_rows = []
    old_sum = pd.read_csv(P2_DIR / "multi_outcome_summary.csv").set_index(
        ["outcome", "feature_set"]
    )
    for out_name, hf_col, hf_se in (
        ("daily_heat", "heat", "heat_se"),
        ("peak_afternoon_heat", "hot_afternoon", "hot_afternoon_se"),
        ("warm_night_waste", "warm_night", "warm_night_se"),
        ("cold_electrification", "cold", "cold_se"),
    ):
        for fs in ("observables", "observables + pre2025_sig"):
            g = cate[(cate["outcome"] == out_name) & (cate["feature_set"] == fs)].set_index(
                "site_code"
            )
            ag_cf = hcml.agreement(g["tau_cf_raw"], hf[hf_col], hf[hf_se])
            ag_rl = hcml.agreement(g["tau_rlearner"], hf[hf_col], hf[hf_se])
            ag_post = hcml.agreement(g["tau_cf_raw"], g["slope_post2025"], g["slope_post2025_se"])
            # Also evaluate zero-shot T0-gamma counterfactual probe on the exact same intersected cohort
            t0_col = (
                "cf_heat_slope_warmctx_pct"
                if out_name in ("daily_heat", "warm_night_waste")
                else (
                    "cf_pk16_20_heat_slope_warmctx_pct"
                    if out_name == "peak_afternoon_heat"
                    else "cf_cold_slope_coolctx_pct"
                )
            )
            t0_s = cf_slopes[cf_slopes["model"] == "t0gamma"].set_index("site_code")[t0_col] / 100.0
            ag_t0 = hcml.agreement(t0_s.reindex(g.index), hf[hf_col], hf[hf_se])
            clean_rows.append(
                {
                    "outcome": out_name,
                    "feature_set": fs,
                    "n_sites": ag_cf["sites"],
                    "cf_corr": ag_cf["corr"],
                    "cf_cal_slope": ag_cf["calibration_slope"],
                    "cf_true_var_recovered": ag_cf["share_true_variance_recovered"],
                    "rlearner_corr": ag_rl["corr"],
                    "rlearner_true_var_recovered": ag_rl["share_true_variance_recovered"],
                    "post2025_cf_corr": ag_post["corr"],
                    "post2025_cf_var_recovered": ag_post["share_true_variance_recovered"],
                    "tsfm_t0gamma_corr": ag_t0["corr"],
                    "tsfm_t0gamma_var_recovered": ag_t0["share_true_variance_recovered"],
                    "placebo_mean_r2": float(old_sum.loc[(out_name, fs), "placebo_mean_r2"]),
                }
            )
    clean_sum_df = pd.DataFrame(clean_rows)
    clean_sum_df.to_csv(P2_DIR / "multi_outcome_summary_clean.csv", index=False)
    print(
        "\n=== CLEAN MULTI-OUTCOME CAUSAL ML vs ZERO-SHOT T0-GAMMA PROBE (Canonical Site-Specific FE Truth) ==="
    )
    print(clean_sum_df.to_string(index=False))

    # Intersect clean 83-site Causal ML cohort with 79 non-CHP PoC sites
    poc_noc = set(cf_slopes[cf_slopes["site_group"] != "on-site CHP"]["site_code"].unique())

    problems = [
        (
            "summer_peak_cooling_mitigation",
            "peak_afternoon_heat",
            "hot_afternoon",
            +1.0,
            "cf_heat_slope_warmctx_pct",
            "demand_kw",
        ),
        (
            "warm_night_bms_waste_elimination",
            "warm_night_waste",
            "warm_night",
            -1.0,
            "cf_heat_slope_warmctx_pct",
            "equal_site",
        ),
        (
            "winter_cold_snap_resilience",
            "cold_electrification",
            "cold",
            +1.0,
            "cf_cold_slope_coolctx_pct",
            "demand_kw",
        ),
    ]

    curve_rows, sum_rows = [], []
    for pname, outcome, hf_col, sign, tsfm_col, wmode in problems:
        sub_obs = cate[
            (cate["outcome"] == outcome) & (cate["feature_set"] == "observables")
        ].set_index("site_code")
        sub_sig = cate[
            (cate["outcome"] == outcome) & (cate["feature_set"] == "observables + pre2025_sig")
        ].set_index("site_code")
        common = (
            sub_obs.index.intersection(sub_sig.index)
            .intersection(pd.Index(sorted(poc_noc)))
            .intersection(hf.index)
        )
        true_gain = (sign * hf.loc[common, hf_col]).to_numpy(dtype=float)
        ok = np.isfinite(true_gain)
        common = common[ok]
        true_gain = true_gain[ok]
        w = (
            hf.loc[common, "mean_kw"].to_numpy(dtype=float)
            if wmode == "demand_kw"
            else np.ones(len(common))
        )

        # DEC & Region comparators on the exact same intersected cohort
        dec_col = (
            "dec_ac_share"
            if "cooling" in pname
            else ("dec_electric_heating_share" if "winter" in pname else "dec_ac_share")
        )
        dec_raw = pd.to_numeric(hf.loc[common, dec_col], errors="coerce")
        dec_sc = (dec_raw.fillna(dec_raw.median())).to_numpy(dtype=float) * (
            1.0 if "warm_night" not in pname else -1.0
        )

        reg_s = hf.loc[common, "region"].fillna("Unknown")
        reg_sc = np.array(
            [
                float(
                    np.mean(
                        [
                            true_gain[j]
                            for j in range(len(common))
                            if j != i and reg_s.iloc[j] == reg_s.iloc[i]
                        ]
                    )
                )
                if any(j != i and reg_s.iloc[j] == reg_s.iloc[i] for j in range(len(common)))
                else float(np.mean(true_gain))
                for i in range(len(common))
            ]
        )

        rules: dict[str, np.ndarray] = {
            "Oracle (true slope)": true_gain,
            "Zero-shot T0-gamma probe": sign
            * cf_slopes[cf_slopes["model"] == "t0gamma"]
            .set_index("site_code")[tsfm_col]
            .reindex(common)
            .fillna(0.0)
            .to_numpy(),
            "Zero-shot Timestral probe": sign
            * cf_slopes[cf_slopes["model"] == "timestral"]
            .set_index("site_code")[tsfm_col]
            .reindex(common)
            .fillna(0.0)
            .to_numpy(),
            "Zero-shot Chronos-2 probe": sign
            * cf_slopes[cf_slopes["model"] == "chronos2"]
            .set_index("site_code")[tsfm_col]
            .reindex(common)
            .fillna(0.0)
            .to_numpy(),
            "Causal Forest (obs + pre-2025 sig)": (
                sign * sub_sig.loc[common, "tau_cf_raw"]
            ).to_numpy(),
            "R-learner (obs + pre-2025 sig)": (
                sign * sub_sig.loc[common, "tau_rlearner"]
            ).to_numpy(),
            "Causal Forest (observables only)": (
                sign * sub_obs.loc[common, "tau_cf_raw"]
            ).to_numpy(),
            "DEC register rule": dec_sc,
            "NHS region rule": reg_sc,
        }

        boot_idx = rng.integers(0, len(common), size=(n_boot, len(common)))
        _, _, _, oracle_qini = _toc_and_qini(true_gain, true_gain, w, fracs)

        for rname, sc in rules.items():
            toc_arr, qini_arr, autoc, qini_area = _toc_and_qini(sc, true_gain, w, fracs)
            b_q = np.empty(n_boot)
            b_a = np.empty(n_boot)
            b_qc = np.empty((n_boot, len(fracs)))
            for b in range(n_boot):
                bi = boot_idx[b]
                _, bqc, ba, bqa = _toc_and_qini(sc[bi], true_gain[bi], w[bi], fracs)
                b_qc[b] = bqc
                b_a[b] = ba
                b_q[b] = bqa
            pos_g = np.maximum(true_gain, 0.0)
            ord_s = np.argsort(-sc)
            cum_w = np.cumsum(w[ord_s]) / float(w.sum())
            tot_pos = float(np.sum(w[ord_s] * pos_g[ord_s]))
            cap25 = (
                float(np.sum((w[ord_s] * pos_g[ord_s])[cum_w <= 0.25]))
                / max(tot_pos, 1e-12)
                * 100.0
            )
            sum_rows.append(
                {
                    "problem": pname,
                    "rule": rname,
                    "n_sites": int(len(common)),
                    "autoc": round(autoc, 4),
                    "autoc_lo": round(float(np.quantile(b_a, 0.025)), 4),
                    "autoc_hi": round(float(np.quantile(b_a, 0.975)), 4),
                    "qini_area": round(qini_area, 4),
                    "qini_lo": round(float(np.quantile(b_q, 0.025)), 4),
                    "qini_hi": round(float(np.quantile(b_q, 0.975)), 4),
                    "qini_pct_of_oracle": round(100.0 * qini_area / max(oracle_qini, 1e-9), 1),
                    "top25_pos_capture_pct": round(cap25, 1),
                    "p_gt_random": round(float((b_q > 0).mean()), 3),
                }
            )
            for fi, q in enumerate(fracs):
                curve_rows.append(
                    {
                        "problem": pname,
                        "rule": rname,
                        "budget_frac": round(float(q), 2),
                        "qini": round(float(qini_arr[fi]), 4),
                        "qini_lo": round(float(np.quantile(b_qc[:, fi], 0.025)), 4),
                        "qini_hi": round(float(np.quantile(b_qc[:, fi], 0.975)), 4),
                    }
                )

    c_df = pd.DataFrame(curve_rows)
    s_df = pd.DataFrame(sum_rows)
    c_df.to_csv(P2_DIR / "policy_targeting_qini_with_tsfm.csv", index=False)
    s_df.to_csv(P2_DIR / "policy_targeting_summary_with_tsfm.csv", index=False)
    print("\n=== UNIFIED POLICY TARGETING (CAUSAL ML + ZERO-SHOT TSFM PROBES) ===")
    print(s_df.to_string(index=False))
    return s_df


def patch_pillar_shares() -> None:
    sp = P2_DIR / "summary.json"
    if not sp.exists():
        return
    data = json.loads(sp.read_text())
    hf = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "heat_drivers" / "site_features.csv")
    fall_mask = hf["sign"] == "falls with heat"
    rise_mask = hf["sign"] == "rises with heat"
    p2d = data.get("phase_2d_national_policy", {})
    if "pillar1_bms_controls" in p2d:
        p2d["pillar1_bms_controls"]["warm_night_faller_site_share_pct"] = round(
            100.0 * float(fall_mask.mean()), 1
        )
        p2d["pillar1_bms_controls"]["warm_night_faller_demand_share_pct"] = round(
            100.0 * float(hf.loc[fall_mask, "mean_kw"].sum() / hf["mean_kw"].sum()), 1
        )
    if "pillar2_cooling_risers_pv_battery" in p2d:
        p2d["pillar2_cooling_risers_pv_battery"]["cooling_riser_site_share_pct"] = round(
            100.0 * float(rise_mask.mean()), 1
        )
        p2d["pillar2_cooling_risers_pv_battery"]["cooling_riser_demand_share_pct"] = round(
            100.0 * float(hf.loc[rise_mask, "mean_kw"].sum() / hf["mean_kw"].sum()), 1
        )
    sp.write_text(json.dumps(data, indent=2, default=str))
    print("\nPatched exact Pillar 1/2 heat-sign shares in causal_policy/summary.json.")


if __name__ == "__main__":
    patch_pillar_shares()
    run_unseen_event_benchmark()
    run_unified_targeting_with_tsfm()
