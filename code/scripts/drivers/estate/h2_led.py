"""H2: does LED lighting lower evening and night import gradually or in one step?

Hypothesis (stated before the test): sites whose LED coverage rose show a gradual decline in
evening and night import (a drift across the record) rather than a step in the year the
change is reported.

Measure. Daily mean import in three local-time bands: night (00:00-05:00), evening
(18:00-23:00) and day (08:00-17:00). The meter stamps are local wall-clock time stored with a
UTC label, so the hour is read as stored (``common.local_clock``), not converted. For each site and band, log kW is adjusted by OLS for the
cold dose, the heat dose, solar radiation, weekday, bank holidays, Christmas, the school summer
holiday and calendar month (no time trend), and the residuals are averaged by month.

Treatment. The estates returns' LED coverage (% of floor area): the change from 2023/24 to
2024/25 (``D1``) and from 2024/25 to 2025/26 (``D2``), in tens of points; sites without CHP
reporting LED in all three returns.

Shapes, fitted together with site and month effects:
* step: ``D1 x ramp1 + D2 x ramp2``, where ramp1 rises from 0 on 1 April 2024 to 1 on
  31 March 2025 (installations spread over the reporting year) and stays at 1; ramp2 the same
  for 2025/26;
* drift: ``(D1 + D2) x t``, t in years from 1 October 2024, linear over the whole record.
A drift shows as a negative drift slope with a step term near zero; a step as the reverse.
95% intervals: Driscoll-Kraay (``weather_causal.site_vcov``, 3-month lag). The quarterly path
of the D1 coefficient is reported for the figure.

Second confirmation: a permutation placebo (the site doses reshuffled 999 times) for both
terms, and a split by band (the day band is the comparison).

Outputs: ``h2_monthly.csv``, ``h2_shape.csv``, ``h2_path.csv``, ``h2_summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

BANDS = {"night": range(0, 5), "evening": range(18, 23), "day": range(8, 17)}
MIN_PERIODS = {"night": 8, "evening": 8, "day": 16}
MIN_MONTH_DAYS = 15
N_PERM = 999
T0 = pd.Timestamp("2024-10-01")


def band_means() -> pd.DataFrame:
    w = pd.read_parquet(c.PROCESSED / "elec/site/wide_raw.parquet") * 2.0
    local = c.local_clock(w.index)  # stored stamps are local wall time
    day = pd.DatetimeIndex(local.normalize(), name="date")
    out = []
    for band, hours in BANDS.items():
        keep = np.isin(local.hour, list(hours))
        sub = w[keep]
        d = day[keep]
        n = sub.notna().groupby(d).sum()
        m = sub.groupby(d).mean().where(n >= MIN_PERIODS[band])
        s = m.stack().rename("kw").rename_axis(["date", "site_code"]).reset_index()
        out.append(s.assign(band=band))
    out = pd.concat(out, ignore_index=True)
    return out[out["kw"] > 0]


def adjust(bands: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    cols = ["hdd14", "cdd20", "solar_kwh_m2", "holiday", "christmas", "school_summer"]
    x = bands.merge(panel[["site_code", "date", *cols]], on=["site_code", "date"]).dropna()
    rows = []
    for (site, band), g in x.groupby(["site_code", "band"]):
        if len(g) < 365:
            continue
        dow = pd.get_dummies(g["date"].dt.dayofweek).reindex(columns=range(7), fill_value=0)
        moy = pd.get_dummies(g["date"].dt.month).reindex(columns=range(1, 13), fill_value=0)
        xm = np.column_stack(
            [
                np.ones(len(g)),
                g[cols].to_numpy(float),
                dow.to_numpy(float)[:, 1:],
                moy.to_numpy(float)[:, 1:],
            ]
        )
        y = np.log(g["kw"].to_numpy())
        beta, *_ = np.linalg.lstsq(xm, y, rcond=None)
        r = y - xm @ beta
        rows.append(pd.DataFrame({"site_code": site, "band": band, "date": g["date"], "resid": r}))
    d = pd.concat(rows, ignore_index=True)
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    m = d.groupby(["site_code", "band", "month"]).agg(
        resid=("resid", "mean"), days=("resid", "size")
    )
    return m[m["days"] >= MIN_MONTH_DAYS].reset_index()


def ramp(t: pd.Series, a: str, b: str) -> np.ndarray:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return np.clip((t - a).dt.days / (b - a).days, 0, 1).to_numpy()


def regressors(m: pd.DataFrame, dose: pd.DataFrame) -> pd.DataFrame:
    x = m.merge(dose, left_on="site_code", right_index=True)
    mid = x["month"] + pd.Timedelta(days=14)
    x["step1"] = x["d1"] * ramp(mid, "2024-04-01", "2025-04-01")
    x["step2"] = x["d2"] * ramp(mid, "2025-04-01", "2026-04-01")
    x["drift"] = (x["d1"] + x["d2"]) * ((mid - T0).dt.days / 365.25).to_numpy()
    q = x["month"].dt.to_period("Q").astype(str)
    x["quarter"] = q
    return x


def fit_shape(x: pd.DataFrame) -> pd.DataFrame:
    import pyfixest as pf

    data = x.copy()
    vcov, kw = c_site_vcov(data)
    f = pf.feols(
        "resid ~ step1 + step2 + drift | site_code + month_id", data=data, vcov=vcov, vcov_kwargs=kw
    )
    t = f.tidy()
    return t


def c_site_vcov(data: pd.DataFrame):
    from sense_energy.analysis.weather_causal import site_vcov

    data["month_id"] = data["month"].dt.strftime("%Y-%m")
    tid = (data["month"].dt.year * 12 + data["month"].dt.month).to_numpy()
    return site_vcov(data, date_col="month", lag=3, time_index=tid - tid.min())


def fit_path(x: pd.DataFrame) -> pd.DataFrame:
    import pyfixest as pf

    data = x.copy()
    ref = data["month"] < pd.Timestamp("2024-04-01")
    qs = sorted(data.loc[~ref, "quarter"].unique())
    names = []
    for q in qs:
        n = "q_" + q.replace("Q", "_")
        data[n] = data["d1"] * (data["quarter"] == q)
        names.append(n)
    vcov, kw = c_site_vcov(data)
    f = pf.feols(
        f"resid ~ {' + '.join(names)} + step2 | site_code + month_id",
        data=data,
        vcov=vcov,
        vcov_kwargs=kw,
    )
    t = f.tidy().loc[names]
    t.index = qs
    return t.rename_axis("quarter").reset_index()


def demean(a: np.ndarray, g1: np.ndarray, g2: np.ndarray, iters: int = 30) -> np.ndarray:
    a = a.copy()
    for _ in range(iters):
        for g in (g1, g2):
            s = np.zeros((g.max() + 1, a.shape[1]))
            np.add.at(s, g, a)
            n = np.bincount(g, minlength=g.max() + 1)[:, None]
            a -= (s / np.maximum(n, 1))[g]
    return a


def permutation(x: pd.DataFrame, rng) -> np.ndarray:
    """Step and drift coefficients with the site doses reshuffled across sites."""
    sites = x["site_code"].to_numpy()
    g1 = pd.factorize(sites)[0]
    g2 = pd.factorize(x["month"])[0]
    y = demean(x[["resid"]].to_numpy(), g1, g2)[:, 0]
    mid = x["month"] + pd.Timedelta(days=14)
    r1 = ramp(mid, "2024-04-01", "2025-04-01")
    r2 = ramp(mid, "2025-04-01", "2026-04-01")
    tt = ((mid - T0).dt.days / 365.25).to_numpy()
    dose = x.groupby("site_code")[["d1", "d2"]].first()
    out = np.empty((N_PERM, 3))
    for i in range(N_PERM):
        p = dose.iloc[rng.permutation(len(dose))].to_numpy()
        pd_ = pd.DataFrame(p, index=dose.index, columns=["d1", "d2"]).reindex(sites).to_numpy()
        xm = np.column_stack([pd_[:, 0] * r1, pd_[:, 1] * r2, (pd_[:, 0] + pd_[:, 1]) * tt])
        xm = demean(xm, g1, g2)
        out[i] = np.linalg.lstsq(xm, y, rcond=None)[0]
    return out


def run() -> dict:
    df = c.panel()
    sites = pd.Index(sorted(df["site_code"].unique()))
    meta = c.site_meta(sites)
    ch = c.eric_changes(sites)
    ok = ch[["led_pct_2023_24", "led_pct_2024_25", "led_pct_2025_26"]].notna().all(axis=1)
    dose = pd.DataFrame(
        {
            "d1": ch["led_change_fy2425"] / 10.0,
            "d2": ch["led_change_fy2526"] / 10.0,
        }
    )[ok & ~meta["chp"].reindex(ch.index).fillna(True)]
    m = adjust(band_means(), df)
    m.to_csv(c.OUT / "h2_monthly.csv", index=False)
    shapes, paths, perms = [], [], {}
    rng = np.random.default_rng(c.SEED)
    for band in BANDS:
        x = regressors(m[m["band"] == band], dose)
        t = fit_shape(x)
        t = t.loc[["step1", "step2", "drift"]].reset_index().rename(columns={"Coefficient": "term"})
        t["band"] = band
        t["sites"] = x["site_code"].nunique()
        shapes.append(t)
        p = fit_path(x)
        p["band"] = band
        paths.append(p)
        perm = permutation(x, rng)
        obs = t.set_index("term")["Estimate"]
        for j, term in enumerate(["step1", "step2", "drift"]):
            perms[(band, term)] = float(
                (np.sum(np.abs(perm[:, j]) >= abs(obs[term])) + 1) / (N_PERM + 1)
            )
    shape = pd.concat(shapes, ignore_index=True)
    shape["p_perm"] = [perms[(b, t)] for b, t in zip(shape["band"], shape["term"], strict=True)]
    for col in ("Estimate", "2.5%", "97.5%"):
        shape[col + "_pct"] = 100 * np.expm1(shape[col])
    shape.to_csv(c.OUT / "h2_shape.csv", index=False)
    path = pd.concat(paths, ignore_index=True)
    path.to_csv(c.OUT / "h2_path.csv", index=False)
    summary = {
        "sites": int(len(dose)),
        "sites_led_up_10pts_fy2425": int((dose["d1"] >= 1).sum()),
        "sites_led_up_10pts_fy2526": int((dose["d2"] >= 1).sum()),
        "sites_led_down_10pts": int(((dose["d1"] <= -1) | (dose["d2"] <= -1)).sum()),
        "median_d1_pts_among_up": float(10 * dose.loc[dose["d1"] >= 1, "d1"].median()),
        "shape": shape[
            ["band", "term", "Estimate_pct", "2.5%_pct", "97.5%_pct", "Pr(>|t|)", "p_perm", "sites"]
        ]
        .round(4)
        .to_dict("records"),
    }
    (c.OUT / "h2_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    return summary


if __name__ == "__main__":
    run()
