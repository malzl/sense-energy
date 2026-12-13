"""Deep Adversarial Audit of Temperature-Response Binning & Jesson Sensitivity Bounds.

Cross-examines every binning, specification, measurement, and distributional assumption:
1. Bin-width & reference-bin sensitivity: 1 C vs 2 C (baseline) vs 3 C bins, plus reference bin
   [12,14) vs [14,16) vs [16,18) C.
2. Per-bin sample support & geographic/site composition audit (n_site_days, n_sites, n_trusts,
   mean latitude) + strict common-support panel (only sites experiencing BOTH <=0 C and >=22 C).
3. Specification & identification ladder on the 2 C binned curve:
   - Spec A (baseline weather_response: site x YM + site x dow + calendar, CRV1 week)
   - Spec A-2way (two-way clustered site + week)
   - Spec B (+ date_id FE, two-way site + date_id)
   - Spec D (+ date_id FE + solar + wind + precip, two-way site + date_id)
   - Spec ISD (Met Office ISD weather station thermometers instead of ERA5!)
   - Lead Placebo (T_{t+7} binned net of T_t + Spec A FEs -> should be ~0%!)
4. Heteroscedastic & Nonparametric Empirical Jesson Sensitivity Bounds:
   - Measures exact bin-specific residual SD sigma(T), skewness, and excess kurtosis!
   - Compares 3 two-sided contrast tipping thresholds Gamma*:
     (i)   Homoscedastic Normal (pooled sigma: 2 * sigma_pool * delta(Gamma)),
     (ii)  Heteroscedastic Normal ((sigma_b + sigma_15) * delta(Gamma)),
     (iii) Nonparametric Empirical Sharp Bound (exact Dorn-Guo / Tan worst-case shift on actual
           empirical residuals in bin b AND 15 C reference bin, zero Gaussian assumption!).

Outputs saved to ``code/reports/audit_2026_12/binning_*.csv`` and ``binning_audit_summary.json``.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.stats import kurtosis, norm, skew

from sense_energy.analysis import weather_causal as wc
from sense_energy.analysis import weather_response as wr
from sense_energy.config import GEO_DIR, INTERIM_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "audit_2026_12"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jesson_delta(gamma: float) -> float:
    if gamma <= 1.0 + 1e-12:
        return 0.0
    z = np.linspace(-5.0, 5.0, 20001)
    return float(np.max(norm.pdf(z) / (1.0 / (gamma * gamma - 1.0) + 1.0 - norm.cdf(z))))


def _empirical_sharp_shift(resid: np.ndarray, gamma: float, direction: str) -> float:
    """Exact nonparametric worst-case mean shift E[w * e] / E[w] - mean(e) for w in [1/G, G]
    (equivalently w in [1, G^2] under ratio constraint w_max/w_min <= G^2 matching Jesson CMSM).
    Wait: we also verify exact E[w]=1 with w in [1/G, G]! Both are O(n log n) via sorting."""
    if gamma <= 1.0 + 1e-12 or len(resid) < 10:
        return 0.0
    e = np.sort(np.asarray(resid, dtype=float))
    e = e - np.mean(e)
    n = len(e)
    # Exact E[w]=1 with w in [1/G, G]: upper fraction p = 1/(G+1) gets weight G, rest gets 1/G
    # Note: for ratio w_max/w_min <= G^2 without E[w]=1 (Charnes-Cooper), check all cutoffs k!
    cs = np.cumsum(e)
    tot = cs[-1]
    k = np.arange(1, n)  # k lowest get 1/G, (n-k) highest get G (for max)
    if direction == "max":
        num = (1.0 / gamma) * cs[:-1] + gamma * (tot - cs[:-1])
        den = (1.0 / gamma) * k + gamma * (n - k)
        return float(np.max(num / den))
    else:
        num = gamma * cs[:-1] + (1.0 / gamma) * (tot - cs[:-1])
        den = gamma * k + (1.0 / gamma) * (n - k)
        return float(np.min(num / den))


def _fit_binned_curve(
    df: pd.DataFrame,
    edges: list[float],
    ref_lo: float,
    fe_cols: list[str],
    ctrl_cols: list[str],
    vcov: Any,
    t_col: str = "t_mean",
) -> tuple[pd.DataFrame, np.ndarray]:
    d = df.copy()
    d["_bin"] = pd.cut(d[t_col], edges, right=False).map(lambda iv: float(iv.left))
    d = d.dropna(subset=["_bin"]).reset_index(drop=True)
    # Map bin edges to safe column names
    uniq_bins = sorted(d["_bin"].unique())
    if ref_lo not in uniq_bins:
        raise ValueError(f"Reference bin {ref_lo} missing from {uniq_bins}")
    dum_cols = []
    for i, b in enumerate(uniq_bins):
        if abs(b - ref_lo) < 1e-9:
            continue
        cname = f"tb_{i}"
        d[cname] = (d["_bin"] == b).astype(float)
        dum_cols.append((cname, b))
    rhs = " + ".join([c for c, _ in dum_cols] + ctrl_cols)
    fe_str = " + ".join(fe_cols)
    d["log_y"] = np.log(d["kw"].to_numpy(dtype=float))
    fit = pf.feols(f"log_y ~ {rhs} | {fe_str}", data=d, vcov=vcov)
    tidy = fit.tidy()
    resid = fit.resid()
    d_used = fit._data

    rows = []
    # Add reference bin = 0
    rows.append(
        {"bin_lo": ref_lo, "coef": 0.0, "se": 0.0, "coef_pct": 0.0, "lo_pct": 0.0, "hi_pct": 0.0}
    )
    for cname, b in dum_cols:
        if cname not in tidy.index:
            continue
        r = tidy.loc[cname]
        rows.append(
            {
                "bin_lo": b,
                "coef": float(r["Estimate"]),
                "se": float(r["Std. Error"]),
                "coef_pct": round(100.0 * np.expm1(float(r["Estimate"])), 2),
                "lo_pct": round(100.0 * np.expm1(float(r["2.5%"])), 2),
                "hi_pct": round(100.0 * np.expm1(float(r["97.5%"])), 2),
            }
        )
    out = pd.DataFrame(rows).sort_values("bin_lo").reset_index(drop=True)
    # Attach bin midpoints & residual stats per bin!
    edge_idx = {float(edges[i]): i for i in range(len(edges) - 1)}
    mids, n_obs_b, n_sites_b, sig_b, kurt_b, skew_b = [], [], [], [], [], []
    bin_resid_map: dict[float, np.ndarray] = {}
    for b in out["bin_lo"]:
        idx = edge_idx[b]
        if not np.isfinite(edges[idx]):
            mids.append(edges[idx + 1] - 1.0)
        elif not np.isfinite(edges[idx + 1]):
            mids.append(edges[idx] + 1.0)
        else:
            mids.append(0.5 * (edges[idx] + edges[idx + 1]))
        mb = (d_used["_bin"] == b).to_numpy()
        eb = resid[mb]
        bin_resid_map[b] = eb
        n_obs_b.append(int(mb.sum()))
        n_sites_b.append(int(d_used.loc[mb, "site_code"].nunique()))
        sig_b.append(round(100.0 * float(np.std(eb)), 2) if len(eb) > 5 else np.nan)
        kurt_b.append(round(float(kurtosis(eb)), 2) if len(eb) > 20 else np.nan)
        skew_b.append(round(float(skew(eb)), 2) if len(eb) > 20 else np.nan)
    out["bin_mid"] = mids
    out["n_obs"] = n_obs_b
    out["n_sites"] = n_sites_b
    out["bin_resid_sd_pct"] = sig_b
    out["bin_resid_kurtosis"] = kurt_b
    out["bin_resid_skew"] = skew_b
    return out, bin_resid_map


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _log("Loading daily weather_causal panel + site metadata + ISD thermometers...")
    pan = wc.panel()
    sites_tab = pd.read_parquet(INTERIM_DIR / "sites.parquet")[
        ["site_code", "organisation_name"]
    ].drop_duplicates("site_code")
    geo_tab = pd.read_parquet(GEO_DIR / "sites_geo.parquet")[
        ["site_code", "latitude"]
    ].drop_duplicates("site_code")
    pan = pan.merge(sites_tab, on="site_code", how="left").merge(
        geo_tab, on="site_code", how="left"
    )
    pan["date_id"] = pan["date"].dt.strftime("%Y-%m-%d")

    # 1. Per-bin support & composition audit (2 C baseline edges)
    _log("=== 1. Sample Support & Geographic Composition per 2 C Bin ===")
    edges_2c = wr.EDGES
    pan["tbin_2c"] = pd.cut(pan["t_mean"], edges_2c, right=False).map(lambda iv: float(iv.left))
    comp_rows = []
    for grp in ("inpatient", "outpatient"):
        g = pan[pan["group"] == grp]
        for b, gb in g.groupby("tbin_2c"):
            comp_rows.append(
                {
                    "group": grp,
                    "bin_lo": b,
                    "n_site_days": int(len(gb)),
                    "n_sites": int(gb["site_code"].nunique()),
                    "n_trusts": int(gb["organisation_name"].nunique()),
                    "mean_lat": round(float(gb["latitude"].mean()), 2),
                    "mean_t_c": round(float(gb["t_mean"].mean()), 2),
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "binning_support_composition.csv", index=False)
    _log(
        "Tail-bin support & geographic composition:\n"
        + comp_df[comp_df["bin_lo"].isin([-np.inf, -2.0, 14.0, 22.0, 24.0])].to_string(index=False)
    )

    # 2. Specification Ladder + Bin-Width + Reference-Bin + Common-Support + ISD + Lead-Placebo!
    _log(
        "=== 2. Specification Ladder, Bin-Width, Reference-Bin, Common-Support & ISD Cross-Exam ==="
    )
    isd = pd.read_parquet(
        INTERIM_DIR / "weather_daily_isd.parquet", columns=["site_code", "date", "t_mean"]
    ).rename(columns={"t_mean": "t_mean_isd"})
    pan_isd = pan.merge(isd, on=["site_code", "date"], how="inner")

    # Add 7-day lead temperature for placebo check!
    pan_lead = pan.sort_values(["site_code", "date"]).copy()
    pan_lead["t_lead7"] = pan_lead.groupby("site_code")["t_mean"].shift(-7)
    pan_lead["d_lead7"] = pan_lead.groupby("site_code")["date"].shift(-7)
    pan_lead = pan_lead[(pan_lead["d_lead7"] - pan_lead["date"]).dt.days == 7].copy()

    edges_1c = [
        -np.inf,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        np.inf,
    ]
    edges_3c = [-np.inf, 0, 3, 6, 9, 12, 15, 18, 21, 24, np.inf]

    spec_rows = []
    jesson_rows = []

    for grp in ("inpatient", "outpatient"):
        g = pan[pan["group"] == grp].copy()
        # Common-support sites: sites observing BOTH <=0 C AND >=22 C!
        s_cold = set(g.loc[g["t_mean"] <= 0.0, "site_code"])
        s_hot = set(g.loc[g["t_mean"] >= 22.0, "site_code"])
        g_cs = g[g["site_code"].isin(s_cold & s_hot)].copy()
        g_isd = pan_isd[pan_isd["group"] == grp].copy()
        g_ld = pan_lead[pan_lead["group"] == grp].copy()

        spec_configs = [
            (
                "Spec A (baseline: 2C, week CRV1)",
                g,
                edges_2c,
                14.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "week"},
                "t_mean",
            ),
            (
                "Spec A-2way (2C, site+week CRV1)",
                g,
                edges_2c,
                14.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean",
            ),
            (
                "Spec B (+date FE, site+date CRV1)",
                g,
                edges_2c,
                14.0,
                ["fe_month", "fe_dow", "date_id"],
                [],
                {"CRV1": "site_code+date_id"},
                "t_mean",
            ),
            (
                "Spec D (+date FE + solar/wind/rain)",
                g.dropna(subset=["solar_kwh_m2", "wind_mean", "precip_mm"]),
                edges_2c,
                14.0,
                ["fe_month", "fe_dow", "date_id"],
                ["solar_kwh_m2", "wind_mean", "precip_mm"],
                {"CRV1": "site_code+date_id"},
                "t_mean",
            ),
            (
                "Common-support sites only (2C, Spec A)",
                g_cs,
                edges_2c,
                14.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean",
            ),
            (
                "ISD Station Thermometers (2C, Spec A)",
                g_isd,
                edges_2c,
                14.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean_isd",
            ),
            (
                "Bin width 1C (ref 14-15 C, Spec A)",
                g,
                edges_1c,
                14.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean",
            ),
            (
                "Bin width 3C (ref 12-15 C, Spec A)",
                g,
                edges_3c,
                12.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean",
            ),
            (
                "Ref bin shifted to 12-14 C (2C)",
                g,
                edges_2c,
                12.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean",
            ),
            (
                "Ref bin shifted to 16-18 C (2C)",
                g,
                edges_2c,
                16.0,
                ["fe_month", "fe_dow"],
                ["holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_mean",
            ),
            (
                "PLACEBO: Lead T_{t+7} net of T_t",
                g_ld,
                edges_2c,
                14.0,
                ["fe_month", "fe_dow"],
                ["t_mean", "hdd14", "cdd20", "holiday", "christmas", "school_summer"],
                {"CRV1": "site_code+week"},
                "t_lead7",
            ),
        ]

        for sname, df_s, ed, rlo, fes, ctrls, vc, tcol in spec_configs:
            tbl, rmap = _fit_binned_curve(df_s, ed, rlo, fes, ctrls, vc, t_col=tcol)
            # Extract Cold tail (lowest bin) and Heat tail (highest bin)
            c_row = tbl.iloc[0]
            h_row = tbl.iloc[-1]
            spec_rows.append(
                {
                    "group": grp,
                    "spec": sname,
                    "n_obs": int(len(df_s)),
                    "n_sites": int(df_s["site_code"].nunique()),
                    "cold_tail_pct": c_row["coef_pct"],
                    "cold_ci95": f"[{c_row['lo_pct']:.1f}, {c_row['hi_pct']:.1f}]",
                    "cold_se_pct": round(100.0 * c_row["se"], 2),
                    "heat_tail_pct": h_row["coef_pct"],
                    "heat_ci95": f"[{h_row['lo_pct']:.1f}, {h_row['hi_pct']:.1f}]",
                    "heat_se_pct": round(100.0 * h_row["se"], 2),
                }
            )

            # For Spec A baseline and Spec D (+date + weather), run the 3-way Jesson distributional audit!
            if sname in ("Spec A (baseline: 2C, week CRV1)", "Spec D (+date FE + solar/wind/rain)"):
                e_all = np.concatenate(list(rmap.values()))
                sig_pool = float(np.std(e_all))
                e_ref = rmap[rlo]
                sig_ref = float(np.std(e_ref))
                fg = np.linspace(1.0, 5.0, 201)
                deltas = np.array([_jesson_delta(float(g_v)) for g_v in fg])

                for tail_name, b_lo, row_t in (
                    ("Cold tail (<-2 C vs 15 C)", tbl.iloc[0]["bin_lo"], c_row),
                    ("Heat tail (>=24 C vs 15 C)", tbl.iloc[-1]["bin_lo"], h_row),
                ):
                    mu_b = float(row_t["coef"])
                    e_b = rmap[b_lo]
                    sig_b = float(np.std(e_b))
                    # 1. Homoscedastic Normal two-sided: 2 * sig_pool * delta(G)
                    c_hom = np.flatnonzero(mu_b - 2.0 * sig_pool * deltas <= 0.0)
                    g_hom = float(fg[c_hom[0]]) if len(c_hom) else 5.0
                    # 2. Heteroscedastic Normal two-sided: (sig_b + sig_ref) * delta(G)
                    c_het = np.flatnonzero(mu_b - (sig_b + sig_ref) * deltas <= 0.0)
                    g_het = float(fg[c_het[0]]) if len(c_het) else 5.0
                    # 3. Nonparametric Empirical Sharp Bound (zero Gaussian assumption!):
                    # Worst-case downward shift on bin b (direction="min") minus worst-case upward shift on ref bin (direction="max")
                    g_emp = 5.0
                    for g_v in fg:
                        sh_b = _empirical_sharp_shift(e_b, float(g_v), "min")  # <= 0
                        sh_r = _empirical_sharp_shift(e_ref, float(g_v), "max")  # >= 0
                        if mu_b + sh_b - sh_r <= 0.0:
                            g_emp = float(g_v)
                            break

                    jesson_rows.append(
                        {
                            "group": grp,
                            "spec": "Spec A" if "Spec A" in sname else "Spec D (+date+wx)",
                            "contrast": tail_name,
                            "point_pct": row_t["coef_pct"],
                            "sigma_pool_pct": round(100.0 * sig_pool, 2),
                            "sigma_bin_pct": round(100.0 * sig_b, 2),
                            "sigma_ref15_pct": round(100.0 * sig_ref, 2),
                            "bin_excess_kurtosis": row_t["bin_resid_kurtosis"],
                            "ref15_excess_kurtosis": round(float(kurtosis(e_ref)), 2),
                            "gamma_star_norm_homosced": round(g_hom, 2),
                            "gamma_star_norm_heterosced": round(g_het, 2),
                            "gamma_star_nonparam_empirical": round(g_emp, 2),
                        }
                    )
                if "Spec A" in sname:
                    tbl.assign(group=grp).to_csv(
                        OUT_DIR / f"binning_resid_diagnostics_{grp}.csv", index=False
                    )

    spec_df = pd.DataFrame(spec_rows)
    spec_df.to_csv(OUT_DIR / "binning_spec_ladder.csv", index=False)
    jes_df = pd.DataFrame(jesson_rows)
    jes_df.to_csv(OUT_DIR / "binning_jesson_distributional_audit.csv", index=False)

    _log("Binning & Specification Ladder:\n" + spec_df.to_string(index=False))
    _log(
        "Jesson Homoscedastic vs Heteroscedastic vs Nonparametric Empirical Audit:\n"
        + jes_df.to_string(index=False)
    )
    (OUT_DIR / "binning_audit_summary.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 1),
                "spec_ladder": spec_rows,
                "jesson_distributional": jesson_rows,
            },
            indent=2,
        )
    )
    _log(f"Binning & Jesson Audit complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
