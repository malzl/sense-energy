"""Weekday demand profiles by realised weather, in standard deviations from each site's mean.

Weather: ERA5 at the grid cell of each site, one value per local calendar day (mean temperature,
mean downward solar irradiance, total precipitation, mean 10 m wind speed). For each site the mean
and standard deviation come from every day of the period. A weekday joins the group of the nearest
whole standard deviation. Demand is scaled by the site's mean on ordinary weekdays. Site profiles
are averaged first, then sites, with equal weights. Descriptive only: season is not removed here.

    python profiles.py            tables for Fig. 5a-d and the supplement
    python profiles.py --cerra    temperature from CERRA instead of ERA5 (check)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from grid import load  # noqa: E402

INTERIM = ROOT / "code/data/interim"
CERRA = ROOT / "code/data/external/weather/cerra"
HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig5_weather"
START, END = "2023-06-01", "2026-05-08"
MIN_DAYS, MIN_SHARE = 3, 0.8  # weekdays per site and group, share of a service group's sites
VARIABLES = {
    "temperature": "t_mean",
    "irradiance": "solar_kwh_m2",
    "precipitation": "precip_mm",
    "wind": "wind_mean",
}
LEVELS = np.arange(-3, 4)
GROUPS = {"All": (0, 1, 2), "Acute": (0,), "Other inpatient": (1,), "Other clinical": (2,)}


def roster():
    r = pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv").sort_values("j")
    return r.site.tolist()


def cerra(sites):
    """Daily mean temperature from three-hourly CERRA analyses (UTC days)."""
    p = pd.read_parquet(CERRA / "tile_points.parquet").set_index("site_code")
    d = pd.concat([pd.read_parquet(f) for f in sorted((CERRA / "tiles").glob("*.parquet"))])
    have = [s for s in sites if s in set(d.site_code)]
    print(
        "CERRA sites",
        len(have),
        "of",
        len(sites),
        "in table of points",
        sum(s in p.index for s in sites),
    )
    t = d[d.site_code.isin(have)].assign(
        date=lambda x: x.datetime.dt.tz_convert("Europe/London").dt.date
    )
    t = t.groupby(["date", "site_code"]).t2m.mean().unstack()
    t.index = pd.to_datetime(t.index)
    return t.reindex(columns=sites) - (273.15 if np.nanmean(t.to_numpy()) > 100 else 0)


def weather(sites):
    w = pd.read_parquet(
        INTERIM / "weather_daily.parquet", columns=["site_code", "date", *VARIABLES.values()]
    )
    w = w[w.site_code.isin(sites) & w.date.between(START, END)]
    out = {
        k: w.pivot(index="date", columns="site_code", values=v)[sites] for k, v in VARIABLES.items()
    }
    out["irradiance"] = out["irradiance"] * 1000 / 24  # kWh per m2 and day to W per m2
    return out


def demand():
    a = load("main")
    y = a["y"].reshape(-1, 48, 77)
    dates = pd.to_datetime(a["wall"][::48]).normalize()
    assert (np.diff(dates) == np.timedelta64(1, "D")).all() and a["slot"][:48].tolist() == list(
        range(48)
    )
    ordinary = (
        (a["weekday"][::48] < 5) & (a["holiday"][::48] == 0) & ~a["clock_change"][::48].astype(bool)
    )
    keep = (dates >= START) & (dates <= END)
    y = np.where(ordinary[:, None, None], y, np.nan)[keep]
    y = np.where(np.isfinite(y).all(1)[:, None], y, np.nan)  # complete days
    return dates[keep], y, np.asarray(a["service"])


def summarise(dates, y, service, table, trend=False):
    x = table.reindex(dates).to_numpy()
    scale = np.nanmean(y, (0, 1))
    z = (x - np.nanmean(x, 0)) / np.nanstd(x, 0)
    level = np.where(np.isfinite(y[:, 0]), np.rint(z), np.nan)
    r = 100 * y / scale
    if (
        trend
    ):  # divide by the site's mean over the surrounding 29 weekday-weeks: removes level shifts
        day = pd.DataFrame(r.mean(1)).rolling(365, center=True, min_periods=60).mean().to_numpy()
        r = 100 * r / day[:, None]
    site = np.full((len(LEVELS), 48, 77), np.nan)
    count = np.zeros((len(LEVELS), 77), int)
    for i, k in enumerate(LEVELS):
        m = level == k
        count[i] = m.sum(0)
        site[i] = np.nanmean(np.where(m[:, None], r, np.nan), 0)
        site[i][:, count[i] < MIN_DAYS] = np.nan
    return dict(site=site, count=count, mean=np.nanmean(x, 0), sd=np.nanstd(x, 0), service=service)


def table(name, s):
    rows = []
    for group, members in GROUPS.items():
        m = np.isin(s["service"], members)
        for i, k in enumerate(LEVELS):
            v = s["site"][i][:, m]
            have = np.isfinite(v[0])
            if have.mean() < MIN_SHARE:
                continue
            w = s["mean"][m] + k * s["sd"][m]
            for h in range(48):
                q = np.percentile(v[h, have], [25, 50, 75])
                rows.append(
                    dict(
                        variable=name,
                        group=group,
                        sd=int(k),
                        slot=h,
                        sites=int(have.sum()),
                        of=int(m.sum()),
                        site_days=int(s["count"][i][m].sum()),
                        weather=w.mean(),
                        mean=v[h, have].mean(),
                        q25=q[0],
                        median=q[1],
                        q75=q[2],
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    np.seterr(all="ignore")
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    HOME.mkdir(exist_ok=True)
    (HOME / "data").mkdir(exist_ok=True)
    sites = roster()
    dates, y, service = demand()
    tables = weather(sites)
    if "--cerra" in sys.argv:
        t = cerra(sites)
        both = t.reindex(dates)
        d = (both - tables["temperature"].reindex(dates)).to_numpy()
        print(
            "CERRA minus ERA5 daily mean: bias",
            np.nanmean(d).round(2),
            "sd",
            np.nanstd(d).round(2),
            "corr",
            np.nanmean(
                [
                    np.corrcoef(a, b)[0, 1]
                    for a, b in zip(
                        both.to_numpy().T,
                        tables["temperature"].reindex(dates).to_numpy().T,
                        strict=True,
                    )
                    if np.isfinite(a).all()
                ]
            ).round(4),
        )
        tables = {"temperature_cerra": t, "temperature": tables["temperature"]}
        have = t.notna().any().to_numpy()
        y = np.where(have, y, np.nan)
    out = pd.concat([table(k, summarise(dates, y, service, v)) for k, v in tables.items()])
    alt = pd.concat(
        [table(k, summarise(dates, y, service, v, trend=True)) for k, v in tables.items()]
    )
    if "--cerra" not in sys.argv:
        out.to_csv(HOME / "data/profiles.csv", index=False, float_format="%.6g")
    for label, o in (("as measured", out), ("level shifts removed", alt)):
        g = o.groupby(["variable", "group", "sd"]).agg(
            sites=("sites", "first"),
            days=("site_days", "first"),
            weather=("weather", "first"),
            daily=("mean", "mean"),
            median=("median", "mean"),
            top=("mean", "max"),
        )
        print(label)
        print(
            g.round(1).to_string()
            if label == "as measured"
            else g[["daily"]].round(1).unstack().to_string()
        )
