"""H9 in more detail: are summers around hospitals in deprived places hotter? Three weather sources, year by year.

Days per summer (June to August) with a maximum above 25 deg C, per standard deviation of deprivation within 5 km, with
the seven NHS regions as controls and with the distance to the coast added. Sources: ERA5 (25 km cells, all sites of the
return), ERA5-Land (9 km) and hourly station readings (ISD), both only for the 275 hospitals of the weather archive.
None of the three resolves the heat of a city block: the result is on the weather of the area.
"""

import numpy as np
import pandas as pd
from base import INTERIM, OUT, era5_days
from hypotheses import EXPOSURE
from tests import jackknife, joined

YEARS = (2023, 2024, 2025)


def coast(d):
    import geopandas as gp
    from base import ROOT

    g = gp.read_file(ROOT / "code/data/geo/countries_uk.geojson").to_crs(27700)
    edge = g.geometry.make_valid().union_all().boundary
    p = gp.GeoSeries(gp.points_from_xy(1000 * d.x, 1000 * d.y), crs=27700)
    return p.distance(edge).to_numpy() / 1000


def main():
    d = joined("2024_25")
    d = d[d[EXPOSURE].notna()].reset_index(drop=True)
    d["coast"] = np.log1p(coast(d))
    x = ((d[EXPOSURE] - d[EXPOSURE].mean()) / d[EXPOSURE].std()).to_numpy()
    out = {
        ("ERA5", y): (
            era5_days(d.latitude, d.longitude, f"{y}-06-01", f"{y}-08-31", "t_max")[1] > 25
        )
        .sum(0)
        .astype(float)
        for y in YEARS
    }
    for name, file in (("ERA5-Land", "weather_daily_land"), ("stations", "weather_daily_isd")):
        w = pd.read_parquet(
            INTERIM / f"{file}.parquet", columns=["site_code", "date", "t_max"]
        ).dropna()
        w = w[w.date.dt.month.isin([6, 7, 8])]
        g = (
            w.assign(hot=w.t_max > 25)
            .groupby(["site_code", w.date.dt.year])
            .hot.agg(["mean", "size"])
            .reset_index()
        )
        for y in YEARS:
            k = g[g.date.eq(y) & g["size"].ge(80)].set_index("site_code")["mean"] * 92
            out[name, y] = k.reindex(d.site_code).to_numpy()
    rows = []
    for (source, y), v in list(out.items()) + [
        ((s, "mean"), np.mean([out[s, y] for y in YEARS], 0))
        for s in ("ERA5", "ERA5-Land", "stations")
    ]:
        ok = np.isfinite(v)
        R = pd.get_dummies(d.nhs[ok]).to_numpy(float)[:, 1:]
        for label, C in (("regions", R), ("regions and coast", np.c_[R, d.coast[ok]])):
            r = jackknife(
                np.c_[np.ones(ok.sum()), x[ok], C], v[ok], pd.factorize(d.trust_code[ok])[0], "ols"
            )
            rows.append(
                dict(
                    source=source,
                    summer=y,
                    controls=label,
                    sites=int(ok.sum()),
                    trusts=r["trusts"],
                    mean_days=v[ok].mean(),
                    effect=r["b"],
                    lo95=r["lo"],
                    hi95=r["hi"],
                    p=r["p"],
                )
            )
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "heat_hazard.csv", index=False, float_format="%.4g")
    print(o.round(3).to_string())
    print(
        "rank correlation of deprivation with the distance to the coast",
        d[EXPOSURE].corr(d.coast, method="spearman").round(2),
    )


def reports():
    """Do sites in hotter places report overheating more often? Hot days of the same summer, per standard deviation."""
    from base import controls
    from tests import points, shown

    rows = []
    for year in ("2024_25", "2025_26"):
        d = joined(year)
        d["hot"] = (
            era5_days(d.latitude, d.longitude, f"{year[:4]}-06-01", f"{year[:4]}-08-31", "t_max")[1]
            > 25
        ).sum(0)
        d = d[d.over.notna()].reset_index(drop=True)
        for label, regions, within in (
            ("controls", False, False),
            ("and regions", True, False),
            ("within a trust", False, True),
        ):
            s = d
            if within:
                g = d.groupby("trust_code").over
                s = d[(g.transform("sum") > 0) & (g.transform("mean") < 1)].reset_index(drop=True)
            C = controls(
                s.assign(temp=0.0), "elec", regions=regions
            )  # hot days replace the mean temperature
            x = (s.hot - d.hot.mean()) / d.hot.std()
            trust = pd.factorize(s.trust_code)[0]
            X = np.c_[np.ones(len(s)), x, C[:, 1:]]
            if within:
                X = np.c_[X, np.eye(trust.max() + 1)[trust][:, 1:]]
            r = jackknife(X, s.over.to_numpy(float), trust, "logit", None if within else points)
            rows.append(
                dict(
                    year=year,
                    version=label,
                    sites=len(s),
                    trusts=r["trusts"],
                    hot_days_mean=d.hot.mean(),
                    hot_days_sd=d.hot.std(),
                    p=r["p"],
                    **shown(r, "logit"),
                )
            )
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "overheating_and_hot_days.csv", index=False, float_format="%.4g")
    print(o.round(3).to_string())


if __name__ == "__main__":
    import sys

    {"places": main, "reports": reports}[sys.argv[1] if len(sys.argv) > 1 else "places"]()
