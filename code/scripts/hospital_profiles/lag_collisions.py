"""Descriptive timing of local injury collisions and wet weather. No individual linkage.

Each collision can enter at most once in any analysis. Fit conditional Poisson
models within location x calendar month x weekday strata. Only summaries are saved.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import t as student
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "code/data"
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
OUT = ROOT / "results/experiments/clinical_review/profiles/lags"
DATES = pd.date_range("2023-06-01", "2025-05-31")
LAGS = range(4)
EXPOSURES = [(name, d) for name in ("rain_ge10mm", "rh_ge90pct") for d in LAGS]


def inputs():
    s = pd.read_csv(PANEL / "roster.csv").site
    geo = pd.read_parquet(DATA / "geo/sites_geo.parquet").set_index("site_code")
    points = geo.loc[s, ["eastings", "northings"]]
    assert len(points) == 77 and points.notna().all().all()
    locations = points.drop_duplicates()
    codes = locations.index
    w = pd.read_parquet(DATA / "interim/weather_daily.parquet")
    days = pd.date_range(DATES.min() - np.timedelta64(3, "D"), DATES.max())
    w = w[w.site_code.isin(s) & w.date.isin(days)]
    local = days.tz_localize("Europe/London")
    ends = (days + np.timedelta64(1, "D")).tz_localize("Europe/London")
    hours = (ends - local).total_seconds().to_numpy() / 3600

    def feature(k):
        a = w.pivot(index="site_code", columns="date", values=k).loc[s, days]
        assert np.isfinite(a.to_numpy()).all()
        # Sites sharing a postcode point must also have identical exposure series.
        by_loc = a.loc[codes].to_numpy(dtype=float)
        idx = pd.MultiIndex.from_frame(locations).get_indexer(pd.MultiIndex.from_frame(points))
        np.testing.assert_array_equal(by_loc[idx], a.to_numpy())
        return by_loc

    np.testing.assert_array_equal(feature("n_hours"), np.tile(hours, (len(codes), 1)))
    snow = feature("snow_mm_we")
    rain = np.maximum(0, feature("precip_mm") - snow)
    humidity = feature("rh_mean")
    temperature = feature("t_mean")
    wind = feature("wind_mean")
    with np.load(PANEL / "panel.npz") as a:
        idx = pd.DatetimeIndex(a["day"][::48]).get_indexer(DATES)
        assert idx.min() >= 0
        holiday = a["holiday"][::48][idx].astype(bool)
        clock = a["clock_change"][::48][idx].astype(bool)

    e = pd.read_parquet(
        DATA / "external/dft/stats19/collisions.parquet",
        columns=["collision_id", "date", "event_local", "easting", "northing", "release_status"],
    )
    e = e[e.date.isin(DATES)]
    assert e.date.nunique() == len(DATES) and e.release_status.eq("final").all()
    assert e.event_local.dt.normalize().eq(e.date).all()
    assert e.collision_id.notna().all() and e.collision_id.is_unique
    coverage = {}
    for year in (None, 2024):
        events = e[e.date.dt.year.eq(year)] if year else e
        columns = days.year == year if year else np.ones(len(days), dtype=bool)
        coverage[year] = dict(
            gb_total=len(events),
            gb_unmapped=events[["easting", "northing"]].isna().any(axis=1).sum(),
            sites=len(s),
            distinct_rain_series=np.unique(rain[:, columns], axis=0).shape[0],
        )
    e = e.dropna(subset=["easting", "northing"])
    ds, nearest = cKDTree(locations.to_numpy()).query(
        e[["easting", "northing"]].to_numpy(dtype=float), k=2
    )
    assert not np.isclose(ds[ds[:, 0] <= 5000, 0], ds[ds[:, 0] <= 5000, 1], atol=1e-8, rtol=0).any()
    assert len(DATES) == 731
    loc, day = np.indices((len(codes), len(DATES)))
    d = DATES[day.ravel()]
    frame = pd.DataFrame(
        dict(
            loc=loc.ravel(),
            day=d,
            month=d.year * 12 + d.month,
            holiday=holiday[day.ravel()],
            clock=clock[day.ravel()],
        )
    )
    for radius in (2000, 5000):
        use = ds[:, 0] <= radius
        counts = np.zeros_like(loc)
        np.add.at(counts, (nearest[use, 0], DATES.get_indexer(e.date[use])), 1)
        assert counts.sum() == use.sum() and (counts.sum(1) > 0).all()
        frame[f"within_{radius}"] = counts.ravel()
    for lag in LAGS:
        pos = (loc, day + 3 - lag)
        frame[f"rain_ge10mm_{lag}"] = rain[pos].ravel() >= 10
        frame[f"rh_ge90pct_{lag}"] = humidity[pos].ravel() >= 90
        frame[f"temp_{lag}"] = temperature[pos].ravel()
        frame[f"snow_{lag}"] = snow[pos].ravel() >= 1
        frame[f"wind_{lag}"] = wind[pos].ravel()
    return frame, coverage


def conditional_poisson(y, x, strata, month):
    """Condition on each matched stratum's total. Sandwich SE across calendar months."""
    n = np.bincount(strata, y)
    b = np.zeros(x.shape[1])
    for _ in range(25):
        a = np.exp(x @ b)
        p = a / np.bincount(strata, a)[strata]
        mu = n[strata] * p
        xbar = np.column_stack([np.bincount(strata, p * col) for col in x.T])
        z = x - xbar[strata]
        residual = y - mu
        hessian = (z.T * mu) @ z
        step = np.linalg.solve(hessian, z.T @ residual)
        if abs(step).max() < 1e-10:
            break
        b += step
    else:
        raise ArithmeticError("Conditional Poisson fit did not converge")
    np.testing.assert_allclose(np.bincount(strata, mu), n, atol=1e-9)
    scores = np.column_stack([np.bincount(month, residual * col) for col in z.T])
    assert np.abs(scores.sum(0)).max() < 1e-5
    k = len(scores)
    influence = scores @ np.linalg.inv(hessian)
    se = np.sqrt((influence**2).sum(0) * k / (k - 1))
    return b, se * student.ppf(0.975, df=k - 1)


def analyse(frame, radius, year, coverage):
    eligible = frame.day.dt.year.eq(year) if year else np.ones(len(frame), dtype=bool)
    usable = eligible & ~frame.holiday & ~frame.clock
    d = frame.loc[usable]
    y = d[f"within_{radius}"].to_numpy(dtype=float)
    month = pd.factorize(d.month)[0]
    strata = pd.factorize(pd.MultiIndex.from_arrays([d["loc"], month, d.day.dt.weekday]))[0]
    assert np.bincount(strata).min() >= 2
    x = np.column_stack([d[f"{name}_{lag}"] for name, lag in EXPOSURES]).astype(float)
    controls = []
    for lag in LAGS:
        t = d[f"temp_{lag}"].to_numpy(dtype=float)
        controls.extend(
            [
                t,
                *[np.maximum(0, t - cut) for cut in (5, 15.5, 20)],
                d[f"snow_{lag}"],
                d[f"wind_{lag}"],
            ]
        )
    full = np.column_stack([x, *controls])
    b, ci = conditional_poisson(y, full, strata, month)
    key = dict(period="2024" if year else "Jun2023_May2025", radius_m=radius)
    summary = dict(
        **key,
        **coverage,
        dates=d.day.nunique(),
        areas=d["loc"].nunique(),
        months=d.month.nunique(),
        area_days=len(d),
        matched_strata=len(np.unique(strata)),
        nearby_including_excluded_dates=frame.loc[eligible, f"within_{radius}"].sum(),
        collisions=int(y.sum()),
        excluded_dates=frame.loc[eligible & ~usable, "day"].nunique(),
    )
    rows = []
    for j, (name, lag) in enumerate(EXPOSURES):
        event = x[:, j].astype(bool)
        varying = (np.bincount(strata, event) > 0) & (np.bincount(strata, ~event) > 0)
        match = varying[strata]
        # Calendar-only matched comparison and a joint weather sensitivity.
        bb, cc = conditional_poisson(y, x[:, [j]], strata, month)
        for tag, estimate, halfwidth in [
            ("calendar", bb[0], cc[0]),
            ("joint_weather", b[j], ci[j]),
        ]:
            ratios = np.exp([estimate, estimate - halfwidth, estimate + halfwidth])
            rows.append(
                dict(
                    **key,
                    design=tag,
                    exposure=name,
                    lag_days=lag,
                    exposed_area_days=event.sum(),
                    exposed_dates=d.day[event].nunique(),
                    matched_exposed_area_days=(match & event).sum(),
                    matched_exposed_collisions=int(y[match & event].sum()),
                    matched_other_area_days=(match & ~event).sum(),
                    matched_other_collisions=int(y[match & ~event].sum()),
                    count_ratio=ratios[0],
                    lower95=ratios[1],
                    upper95=ratios[2],
                )
            )
    return summary, rows


def run():
    frame, coverage = inputs()
    summary, estimates = [], []
    for radius, year in [(5000, None), (2000, None), (5000, 2024)]:
        row, block = analyse(frame, radius, year, coverage[year])
        summary.append(row)
        estimates.extend(block)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, records in [("coverage", summary), ("estimates", estimates)]:
        result = pd.DataFrame(records)
        assert result.notna().all().all()
        result.to_csv(OUT / f"collisions_{name}.csv", index=False, float_format="%.8g")
    print(pd.DataFrame(summary).to_string(index=False))
    print(
        result[
            [
                "period",
                "radius_m",
                "exposure",
                "design",
                "lag_days",
                "count_ratio",
                "lower95",
                "upper95",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
