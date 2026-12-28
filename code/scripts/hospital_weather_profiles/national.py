"""Annual electricity use per floor area across NHS sites in England, before and after controls.

NHS Estates Returns (ERIC) 2024/25, sites that report electricity, gross internal area and a
position; repeated with 2025/26. Electricity use = purchased and other supplies + output of combined
heat and power (CHP) - exports. Outcome: log kWh per m2. Weather: mean temperature April to March
from ERA5 at 275 hospital positions, averaged over the three nearest. Standard errors cluster on
trusts. Regions are NHS commissioning regions: north = North East and Yorkshire, North West;
south = East of England, London, South East, South West.

Writes fig5_weather/data/national_{steps,regions,cells}.csv: aggregates; cells hold at least ten
sites from at least two trusts.
"""

import numpy as np
import pandas as pd
from profiles import HOME, INTERIM

TYPES = {
    "General acute hospital": "acute",
    "Mixed service hospital": "acute",
    "Specialist hospital (acute only)": "acute",
    "Community hospital (with inpatient beds)": "community",
    "Other inpatient": "community",
    "Mental Health (including Specialist services)": "mental health",
    "Mental Health and Learning Disabilities": "mental health",
    "Learning Disabilities": "mental health",
    "Non inpatient": "non-inpatient",
}
STEPS = [
    ("none", []),
    ("site type", ["type"]),
    ("size, age and CHP", ["type", "size", "age", "chp"]),
    ("temperature", ["type", "size", "age", "chp", "temp"]),
]
CELL = 75.0  # km, British National Grid hexagon width


def table(year, start):
    d = pd.read_parquet(INTERIM / f"eric_{year}_site.parquet")
    d = d[d.site_type.isin(TYPES) & d.latitude.notna() & (d.gia_m2 > 0) & (d.elec_kwh > 0)].copy()
    use = d.elec_kwh + d.chp_elec_output_kwh.fillna(0) - d.exported_elec_kwh.fillna(0)
    d["y"] = use / d.gia_m2
    n = len(d)
    d = d[d.y.between(10, 500)]
    print(year, "sites", n, "in range 10-500 kWh/m2", len(d), "trusts", d.trust_code.nunique())
    w = pd.read_parquet(INTERIM / "weather_daily.parquet", columns=["site_code", "date", "t_mean"])
    w = w[
        w.date.between(start, pd.Timestamp(start) + pd.DateOffset(years=1) - pd.Timedelta(days=1))
    ]
    w = w.groupby("site_code").t_mean.mean()
    c = (
        pd.concat(
            [
                pd.read_parquet(INTERIM / f"eric_{y}_site.parquet")[
                    ["site_code", "latitude", "longitude"]
                ]
                for y in ("2024_25", "2023_24")
                if "latitude" in pd.read_parquet(INTERIM / f"eric_{y}_site.parquet")
            ]
        )
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    p = c.join(w, how="inner").dropna()
    k = np.cos(np.radians(52.5))
    q = (
        np.hypot(
            d.latitude.to_numpy()[:, None] - p.latitude.to_numpy(),
            k * (d.longitude.to_numpy()[:, None] - p.longitude.to_numpy()),
        )
        * 111.2
    )
    near = np.argsort(q, 1)[:, :3]
    d["temp"] = p.t_mean.to_numpy()[near].mean(1)
    print(
        "weather points",
        len(p),
        "median distance",
        np.median(np.take_along_axis(q, near, 1)).round(0),
        "km, 95th",
        np.percentile(np.take_along_axis(q, near, 1), 95).round(0),
    )
    d["type"], d["size"], d["age"] = (
        d.site_type.map(TYPES),
        np.log(d.gia_m2),
        d.mean_build_year.clip(1900) / 10,
    )
    d["chp"] = (d.chp_elec_output_kwh.fillna(0) > 0).astype(float)
    r = d.commissioning_region.str.replace(" COMMISSIONING REGION", "")
    d["nhs"], d["region"] = (
        r,
        np.where(
            r.str.startswith("NORTH"), "North", np.where(r.eq("MIDLANDS"), "Midlands", "South")
        ),
    )
    d["ly"] = np.log(d.y)
    return d.reset_index(drop=True)


def design(d, names):
    X = [np.ones(len(d))]
    for n in names:
        if n == "type":
            X += [(d.type == t).to_numpy(float) for t in sorted(set(TYPES.values()))[1:]]
        elif n == "size":
            z = (d["size"] - d["size"].mean()).to_numpy()
            X += [z, z**2] + [z * (d.type == "acute").to_numpy(float)]
        else:
            X.append((d[n] - d[n].mean()).to_numpy())
    return np.stack(X, 1)


def fit(X, y, groups):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    inv = np.linalg.pinv(X.T @ X)
    s = np.stack([X[groups == g].T @ e[groups == g] for g in np.unique(groups)])
    G = len(s)
    V = G / (G - 1) * inv @ s.T @ s @ inv
    return beta, np.sqrt(np.diag(V)), e


def hexes(d):
    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(
        d.longitude.to_numpy(), d.latitude.to_numpy()
    )
    x, y, w = x / 1000, y / 1000, CELL
    h = w * np.sqrt(3) / 2
    a = np.stack([np.rint(x / w) * w, np.rint(y / (2 * h)) * 2 * h], 1)
    b = np.stack([(np.floor(x / w) + 0.5) * w, (np.floor(y / (2 * h)) + 0.5) * 2 * h], 1)
    xy = np.stack([x, y], 1)
    near = (((xy - a) ** 2).sum(1) <= ((xy - b) ** 2).sum(1))[:, None]
    return np.where(near, a, b)


def main():
    steps, regions, cells = [], [], []
    for year, start in (("2024_25", "2024-04-01"), ("2025_26", "2025-04-01")):
        d = table(year, start)
        y, g = d.ly.to_numpy(), d.trust_code.to_numpy()
        total = ((y - y.mean()) ** 2).sum()
        c = hexes(d)
        for label, names in STEPS:
            X = design(d, names)
            _, _, e = fit(X, y, g)
            R = np.stack([(d.region == r).to_numpy(float) for r in ("North", "Midlands")], 1)
            beta, se, e2 = fit(np.c_[X, R], y, g)
            n7 = np.stack([(d.nhs == r).to_numpy(float) for r in sorted(d.nhs.unique())[1:]], 1)
            e7 = fit(np.c_[X, n7], y, g)[2]
            u = pd.Series(e).groupby(g).transform("mean").to_numpy()  # trust means of what is left
            for k, r in enumerate(("North", "Midlands")):
                b, s = beta[X.shape[1] + k], se[X.shape[1] + k]
                steps.append(
                    dict(
                        year=year,
                        controls=label,
                        region=r,
                        difference_pct=100 * (np.exp(b) - 1),
                        lo95=100 * (np.exp(b - 1.96 * s) - 1),
                        hi95=100 * (np.exp(b + 1.96 * s) - 1),
                        r2_controls=100 * (1 - (e**2).sum() / total),
                        region7_adds=100 * ((e**2).sum() - (e7**2).sum()) / total,
                        trust_mean_share_of_rest=100 * (u**2).sum() / (e**2).sum(),
                        sites=len(d),
                        trusts=len(set(g)),
                    )
                )
            for r in sorted(d.nhs.unique()):
                m = (d.nhs == r).to_numpy()
                regions.append(
                    dict(
                        year=year,
                        controls=label,
                        region=r,
                        sites=m.sum(),
                        pct=100 * (np.exp(e[m].mean()) - 1),
                    )
                )
            if year == "2024_25":
                f = (
                    pd.DataFrame(dict(x=c[:, 0], y=c[:, 1], e=e, t=g))
                    .groupby(["x", "y"])
                    .agg(e=("e", "mean"), sites=("e", "size"), trusts=("t", "nunique"))
                    .reset_index()
                )
                f = f[(f.sites >= 10) & (f.trusts >= 2)]
                cells.append(
                    f.assign(controls=label, pct=100 * (np.exp(f.e) - 1)).drop(columns="e")
                )
                print(
                    label, "cells", len(f), "s.d. of cell means, log %", round(100 * f.e.std(), 1)
                )
    s = pd.DataFrame(steps)
    s.to_csv(HOME / "data/national_steps.csv", index=False, float_format="%.6g")
    pd.DataFrame(regions).to_csv(
        HOME / "data/national_regions.csv", index=False, float_format="%.6g"
    )
    pd.concat(cells).to_csv(HOME / "data/national_cells.csv", index=False, float_format="%.6g")
    print(s.round(1).to_string())
    print(
        pd.DataFrame(regions)
        .pivot_table(index=["year", "region"], columns="controls", values="pct")
        .round(1)[[k for k, _ in STEPS]]
        .to_string()
    )


if __name__ == "__main__":
    main()
