"""Fig. 5a-d with CERRA (5.5 km, three-hourly) in place of ERA5, for all four variables.

Temperature and wind speed are analyses at the stamp. Irradiance and precipitation are sums over the
three hours ending at the stamp, so they count towards the local day of the middle of that period.
Compares daily values and the mean demand of every weather group. Writes data/cerra_check.csv.
"""

import numpy as np
import pandas as pd
from profiles import END, HOME, ROOT, START, demand, roster, summarise, table, weather

TILES = ROOT / "code/data/external/weather/cerra/tiles_weather"


def cerra_weather(sites):
    d = pd.concat([pd.read_parquet(f) for f in sorted(TILES.glob("*.parquet"))])
    d = d[d.site_code.isin(sites)]
    assert not d.duplicated(["site_code", "datetime"]).any() and d.site_code.nunique() == len(sites)
    out = {}
    for name, col, shift, how, scale, offset in (
        ("temperature", "t2m", 0, "mean", 1, -273.15),
        ("irradiance", "ssrd", 90, "sum", 1 / 86_400, 0),
        ("precipitation", "tp", 90, "sum", 1, 0),
        ("wind", "si10", 0, "mean", 1, 0),
    ):
        local = (d.datetime - pd.Timedelta(minutes=shift)).dt.tz_convert("Europe/London")
        g = d[col].astype(float).groupby([local.dt.tz_localize(None).dt.normalize(), d.site_code])
        v = g.agg(how).where(g.count() >= 7).unstack()[sites] * scale + offset
        v.index.name = "date"
        out[name] = v.loc[START:END]
    return out


def main():
    sites = roster()
    dates, y, service = demand()
    era, cer = weather(sites), cerra_weather(sites)
    rows = []
    for k in era:
        a, b = era[k].reindex(dates).to_numpy(), cer[k].reindex(dates).to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        r = [np.corrcoef(a[m, j], b[m, j])[0, 1] for j, m in enumerate(ok.T)]
        print(
            k, "missing CERRA days", int((~np.isfinite(b)).sum()), "| mean ERA5", a[ok].mean().round(2), "CERRA", b[ok].mean().round(2),
            "| correlation mean", np.mean(r).round(3), "lowest site", np.min(r).round(3),
        )  # fmt: skip
        e = table(k, summarise(dates, y, service, era[k]))
        c = table(k, summarise(dates, y, service, cer[k]))
        rows.append(
            e.merge(
                c, on=["variable", "group", "sd", "slot"], how="outer", suffixes=("_era5", "_cerra")
            )
        )
    d = pd.concat(rows)
    d.to_csv(HOME / "data/cerra_check.csv", index=False, float_format="%.6g")
    g = d.groupby(["variable", "group", "sd"])[["mean_era5", "mean_cerra"]].agg("mean")
    g["difference"] = g.mean_cerra - g.mean_era5
    d["gap"] = (d.mean_cerra - d.mean_era5).abs()
    g["largest_half_hour"] = d.groupby(["variable", "group", "sd"]).gap.max()
    print(g.round(1).to_string())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
