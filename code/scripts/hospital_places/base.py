"""Shared inputs: NHS sites in England by year of the estates return (ERIC), controls and paths.

One row per clinical site with a position and a floor area. Outcomes are missing where a site does not report them.
Controls follow hospital_weather_profiles/national.py (type, size, age, CHP, temperature); temperature and heating degree
days (base 15.5 deg C) come from the nearest ERA5 cell, April to March of the return.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "code/scripts" / p) for p in ("hospital_weather_profiles", "hospital_rolling")
]
INTERIM, EXTERNAL = ROOT / "code/data/interim", ROOT / "code/data/external"
HOME = ROOT / "results/experiments/clinical_review/profiles/scenarios"
OUT, PRIVATE = HOME / "places", HOME / "private"
YEARS = ("2024_25", "2025_26")
RAW = {
    "2024_25": ("eric_2024_25/ERIC_-_2024_25_-_Site_data.csv", 0),
    "2025_26": ("eric_2025_26/ERIC - 2025_26 - Site data - v2.csv", 1),
}
INCIDENT = " clinically impactful - Incident type (Select)"
CONTROLS = ["type", "size", "age", "chp", "temp"]


def era5_days(latitude, longitude, first, last, name="t_mean"):
    """Daily values [day, site] of the nearest ERA5 cell."""
    with np.load(INTERIM / "era5_grid_days.npz") as f:
        day = pd.DatetimeIndex(f["date"])
        use = np.asarray((day >= first) & (day <= last))
        i = np.abs(f["lat"][:, None] - np.asarray(latitude)).argmin(0)
        j = np.abs(f["lon"][:, None] - np.asarray(longitude)).argmin(0)
        return day[use], f[name][use][:, i, j].astype(float)


def metric(latitude, longitude):
    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(
        np.asarray(longitude), np.asarray(latitude)
    )
    return np.c_[x, y] / 1000


def sites(year):
    from national import TYPES

    d = pd.read_parquet(INTERIM / f"eric_{year}_site.parquet")
    d = d[d.site_type.isin(TYPES) & d.latitude.notna() & (d.gia_m2 > 0)].reset_index(drop=True)
    zero = lambda k: d[k].fillna(0)  # noqa: E731
    elec = (d.elec_kwh + zero("chp_elec_output_kwh") - zero("exported_elec_kwh")) / d.gia_m2
    d["elec"] = np.log(elec.where((d.elec_kwh > 0) & elec.between(10, 500)))
    fuels = ("gas_kwh", "oil_kwh", "steam_kwh", "hot_water_kwh", "renewable_heat_kwh")
    heat = (sum(zero(k) for k in fuels) - zero("chp_gas_input_kwh")) / d.gia_m2
    d["heat"] = np.log(heat.where(d.elec.notna() & heat.between(20, 1500)))
    d["over"] = (
        (d.overheating_occurrences > 0).astype(float).where(d.overheating_occurrences.notna())
    )
    share = d.max_demand_kw / (0.95 * d.capacity_kva)
    d["load"] = np.log(
        share.where((d.capacity_kva > 0) & (d.max_demand_kw > 0) & share.between(0.01, 1.2))
    )
    b = (d.backlog_high_risk_gbp + d.backlog_significant_risk_gbp) / d.gia_m2
    d["backlog"] = b.clip(upper=b.quantile(0.99))
    file, header = RAW[year]
    r = pd.read_csv(EXTERNAL / file, header=header, dtype=str, encoding="cp1252")
    r.columns = r.columns.str.strip()
    r = r.drop_duplicates("Site Code").set_index("Site Code")
    kinds = r[[k + INCIDENT for k in ("Most", "Second most", "Third most")]].reindex(d.site_code)
    d["failure"] = kinds.isin(["Electrical systems", "Power failure"]).any(axis=1).to_numpy(float)
    d["incidents"] = (kinds.notna() & kinds.ne("Not Applicable")).any(axis=1).to_numpy(float)
    y0 = int(year[:4])
    t = era5_days(d.latitude, d.longitude, f"{y0}-04-01", f"{y0 + 1}-03-31")[1]
    d["temp"], d["hdd"] = t.mean(0), np.log(np.maximum(15.5 - t, 0).sum(0))
    d["type"], d["size"] = d.site_type.map(TYPES), np.log(d.gia_m2)
    d["age"] = d.mean_build_year.clip(1900) / 10
    d["chp"] = (zero("chp_elec_output_kwh") > 0).astype(float)
    d["nhs"] = d.commissioning_region.str.upper().str.replace(" COMMISSIONING REGION", "")
    d[["x", "y"]] = metric(d.latitude, d.longitude)
    return d


def controls(d, outcome="elec", regions=False):
    from national import design

    names = [n if not (n == "temp" and outcome == "heat") else "hdd" for n in CONTROLS]
    X = design(d, names)
    if regions:
        X = np.c_[X, pd.get_dummies(d.nhs).to_numpy(float)[:, 1:]]
    s = X.std(0)
    return X[:, (s > 0) | (np.arange(X.shape[1]) == 0)]


def jumps(outcome, factor=3.0, least=2):
    """Trusts whose sites (at least two) report a mean level that differs by more than ``factor`` between the two years.

    The sites, controls and weather hardly change in one year, so a jump of this size points to the return, not to the
    buildings. Only sites that report in both years are compared.
    """
    a, b = (sites(y).set_index("site_code") for y in YEARS)
    j = a[["trust_code", outcome]].join(b[outcome], rsuffix="_2", how="inner").dropna()
    g = (j[outcome] - j[f"{outcome}_2"]).groupby(j.trust_code).agg(["mean", "size"])
    return set(g.index[(g["mean"].abs() > np.log(factor)) & (g["size"] >= least)]), g


def trust_weights(trust, draws=2999, seed=20261227):
    """First row ones, then exponential weights per trust."""
    code, u = pd.factorize(np.asarray(trust))
    return np.r_[
        [np.ones(len(code))], np.random.default_rng(seed).exponential(size=(draws, len(u)))[:, code]
    ]


def interval(v):
    return dict(estimate=v[0], lo95=np.percentile(v[1:], 2.5), hi95=np.percentile(v[1:], 97.5))


if __name__ == "__main__":
    for k in YEARS:
        s = sites(k)
        c = ["elec", "heat", "over", "load", "backlog", "failure", "incidents"]
        print(k, len(s), "sites", s.trust_code.nunique(), "trusts")
        print(
            pd.DataFrame(
                dict(
                    n=s[c].notna().sum(),
                    trusts=[s.trust_code[s[k2].notna()].nunique() for k2 in c],
                    positive=(s[c] > 0).sum(),
                    mean=s[c].mean(),
                    sd=s[c].std(),
                )
            )
            .round(3)
            .to_string()
        )
