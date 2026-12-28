"""What do daily visits at about 470 NHS areas and demand at 77 sites do when the local weather changes?

Two comparisons for each weather condition:
  calendar   same place, month and weekday (as Fig. 7b)
  same day   also the same date: places that met the condition against places that did not
Outcome log visits (2024) or log daily grid demand (January 2023 to May 2026), so effects are in per cent.
Intervals: Driscoll-Kraay errors (sums over places by date, Bartlett lag 14 days), t with (event dates - 1)
degrees of freedom. Bank holidays and 24-31 December are left out.

    python visits_national.py effects | slopes | curves | conditions | lags | groups | distance
Writes figure_agent/current/explore/data/*.csv (aggregates only).
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student
from visit_areas import INTERIM, ROOT, areas, source

EXPLORE = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/explore"
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
CONDITIONS = {
    "minimum <0 °C": lambda w: w["t_min"] < 0,
    "daily mean ≤5 °C": lambda w: w["t_mean"] <= 5,
    "daily mean ≥18 °C": lambda w: w["t_mean"] >= 18,
    "daily mean ≥20 °C": lambda w: w["t_mean"] >= 20,
    "rain ≥10 mm": lambda w: w["precip"] - w["snow"] >= 10,
    "snowfall ≥1 mm": lambda w: w["snow"] >= 1,
    "wind ≥8 m/s": lambda w: w["wind"] >= 8,
}


def local_weather(dates, lat, lon):
    with np.load(INTERIM / "era5_grid_days.npz") as g:
        k = pd.DatetimeIndex(g["date"]).get_indexer(dates)
        assert (k >= 0).all()
        i = np.abs(g["lat"][:, None] - lat).argmin(0)
        j = np.abs(g["lon"][:, None] - lon).argmin(0)
        near = (np.abs(g["lat"][i] - lat) <= 0.13) & (np.abs(g["lon"][j] - lon) <= 0.13)
        return {
            v: g[v][k][:, i, j].astype(float)
            for v in ("t_mean", "t_min", "t_max", "precip", "snow", "wind")
        }, near


def visits():
    import geopandas as gp

    a = areas()
    c = source()[0][a.index]
    p = gp.GeoSeries(gp.points_from_xy(a.x, a.y), crs=27700).to_crs(4326)
    a["lat"], a["lon"] = p.y.to_numpy(), p.x.to_numpy()
    w, near = local_weather(c.index, a.lat.to_numpy(), a.lon.to_numpy())
    keep = (a.days.eq(366) & a.median_visits.ge(50)).to_numpy() & near
    y = np.log(c.to_numpy(float))[:, keep]
    d = c.index
    y[(d.month == 12) & (d.day >= 24)] = np.nan
    return d, y, {k: v[:, keep] for k, v in w.items()}, a[keep]


def demand():
    r = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    with np.load(PANEL / "panel.npz") as f:
        d = pd.DatetimeIndex(f["day"][::48])
        y = f["y"].reshape(-1, 48, 77).astype(float).sum(1)
        y[f["clock_change"][::48].astype(bool)] = np.nan
    from grid import load

    xy = np.asarray(load("main")["coords"])[:77]
    use = (d >= "2023-06-01") & ~((d.month == 12) & (d.day >= 24))
    d, y = d[use], y[use]
    w, near = local_weather(d, xy[:, 0], xy[:, 1])
    y[y <= 0] = np.nan
    service = np.select(
        [r.acute.to_numpy(bool), r.inpatient.to_numpy(bool)],
        ["acute", "other inpatient"],
        "other clinical",
    )
    return (
        d,
        np.log(y)[:, near],
        {k: v[:, near] for k, v in w.items()},
        pd.DataFrame(dict(lat=xy[:, 0], lon=xy[:, 1], kind=service, trust=r.trust.to_numpy()))[
            near
        ].reset_index(drop=True),
    )


def holidays(d):
    with np.load(PANEL / "panel.npz") as f:
        h = pd.Series(f["holiday"][::48].astype(bool), pd.DatetimeIndex(f["day"][::48]))
    return h.reindex(d).fillna(False).to_numpy(bool)


def within(z, cell, day, rounds=60):
    """Remove place x month x weekday means (and date means if ``day``) from date x place arrays, NaN aware."""
    z = z.copy()
    seen = np.isfinite(z)
    codes, u = pd.factorize(cell)
    onehot = np.eye(len(u))[codes]
    n = onehot.T @ seen
    for _ in range(rounds if day else 1):
        m = onehot.T @ np.where(seen, z, 0) / np.maximum(n, 1)
        z -= m[codes]
        if day:
            z -= np.nanmean(np.where(seen, z, np.nan), 1, keepdims=True)
    return z


def fit(y, X, d, events, lag=14):
    """Pooled least squares on demeaned arrays with Driscoll-Kraay errors. X: list of date x place."""
    s = np.isfinite(y)
    Z = np.stack([np.where(s, x, 0) for x in X], -1)
    A = np.einsum("tik,til->kl", Z, Z)
    b = np.linalg.solve(A, np.einsum("tik,ti->k", Z, np.where(s, y, 0)))
    e = np.where(s, y - np.einsum("tik,k->ti", Z, b), 0)
    g = np.einsum("tik,ti->tk", Z, e)
    full = (
        pd.DataFrame(g, index=d).reindex(pd.date_range(d.min(), d.max()), fill_value=0).to_numpy()
    )
    S = full.T @ full
    for h in range(1, lag + 1):
        c = full[h:].T @ full[:-h]
        S += (1 - h / (lag + 1)) * (c + c.T)
    V = np.linalg.solve(A, np.linalg.solve(A, S).T)
    q = student.ppf(0.975, np.maximum(np.asarray(events) - 1, 1))
    se = np.sqrt(np.diag(V))
    return 100 * np.expm1(b), 100 * np.expm1(b - q * se), 100 * np.expm1(b + q * se)


def prepare(name):
    d, y, w, info = visits() if name == "visits" else demand()
    keep = ~holidays(d) & np.isfinite(y).any(1)
    d, y, w = d[keep], y[keep], {k: v[keep] for k, v in w.items()}
    cell = d.year * 10000 + d.month * 100 + d.dayofweek
    return d, y, w, info, cell


def mask(y, x):
    return np.where(np.isfinite(y), x.astype(float), np.nan)


def effects():
    rows = []
    for name in ("visits", "demand"):
        d, y, w, info, cell = prepare(name)
        for design in ("calendar", "same day"):
            yy = within(y, cell, design == "same day")
            for label, rule in CONDITIONS.items():
                x = mask(y, rule(w))
                dates = int((np.nansum(x, 1) > 0).sum())
                if dates < 4:
                    continue
                b, lo, hi = fit(yy, [within(x, cell, design == "same day")], d, [dates])
                rows.append(
                    dict(
                        outcome=name,
                        design=design,
                        condition=label,
                        places=y.shape[1],
                        dates=dates,
                        place_days=int(np.nansum(x)),
                        pct=b[0],
                        lo95=lo[0],
                        hi95=hi[0],
                    )
                )
    return save(rows, "weather_effects")


def slopes():
    """Per degree below 12 and above 18, and per 10 mm of rain: the same-date test has power here, because places
    differ in temperature by several degrees on every date. Demand also for 2024 alone, the year of the visits."""
    rows = []
    for name in ("visits", "demand", "demand 2024"):
        d, y, w, info, cell = prepare(name.split()[0])
        if name.endswith("2024"):
            m = d.year == 2024
            d, y, w, cell = d[m], y[m], {k: v[m] for k, v in w.items()}, cell[m]
        terms = {
            "1 °C colder, below 12 °C": np.maximum(12 - w["t_mean"], 0),
            "1 °C warmer, above 18 °C": np.maximum(w["t_mean"] - 18, 0),
            "10 mm more rain": (w["precip"] - w["snow"]) / 10,
        }
        for design in ("calendar", "same day"):
            day = design == "same day"
            b, lo, hi = fit(
                within(y, cell, day),
                [within(mask(y, x), cell, day) for x in terms.values()],
                d,
                [int((v > 0).any(1).sum()) for v in terms.values()],
            )
            rows += [
                dict(
                    outcome=name,
                    design=design,
                    term=k,
                    places=y.shape[1],
                    pct=b[i],
                    lo95=lo[i],
                    hi95=hi[i],
                )
                for i, k in enumerate(terms)
            ]
    return save(rows, "weather_slopes")


EDGES = [-np.inf, 0, 3, 6, 9, 12, 15, 18, 21, np.inf]


def curves():
    """Visits and demand by realised daily mean temperature, against days of 12-15 degrees at the same place,
    in the same month and on the same weekday."""
    rows = []
    for name in ("visits", "demand"):
        d, y, w, info, cell = prepare(name)
        k = np.digitize(w["t_mean"], EDGES[1:-1])
        ref = 5
        bins = [b for b in range(len(EDGES) - 1) if b != ref and (k == b).any(1).sum() >= 5]
        dates = [int(((k == b) & np.isfinite(y)).any(1).sum()) for b in bins]
        b, lo, hi = fit(
            within(y, cell, False), [within(mask(y, k == j), cell, False) for j in bins], d, dates
        )
        for i, j in enumerate(bins):
            rows.append(
                dict(
                    outcome=name,
                    temperature=w["t_mean"][(k == j) & np.isfinite(y)].mean(),
                    low=EDGES[j],
                    high=EDGES[j + 1],
                    places=y.shape[1],
                    dates=dates[i],
                    pct=b[i],
                    lo95=lo[i],
                    hi95=hi[i],
                )
            )
        rows.append(
            dict(
                outcome=name,
                temperature=w["t_mean"][(k == ref) & np.isfinite(y)].mean(),
                low=12,
                high=15,
                places=y.shape[1],
                dates=int((k == ref).any(1).sum()),
                pct=0,
                lo95=0,
                hi95=0,
            )
        )
    return save(sorted(rows, key=lambda r: (r["outcome"], r["temperature"])), "weather_curves")


def conditions():
    """Snow, rain and wind as observed and with the daily mean temperature held constant (3-degree groups)."""
    rows = []
    for name in ("visits", "demand"):
        d, y, w, info, cell = prepare(name)
        k = np.digitize(w["t_mean"], EDGES[1:-1])
        yy = within(y, cell, False)
        T = [within(mask(y, k == j), cell, False) for j in range(len(EDGES) - 1) if j != 5]
        for label in ("snowfall ≥1 mm", "rain ≥10 mm", "wind ≥8 m/s"):
            x = mask(y, CONDITIONS[label](w))
            dates = int((np.nansum(x, 1) > 0).sum())
            for design, X in (("as observed", []), ("same temperature", T)):
                b, lo, hi = fit(yy, [within(x, cell, False), *X], d, [dates] * (1 + len(X)))
                rows.append(
                    dict(
                        outcome=name,
                        condition=label,
                        design=design,
                        places=y.shape[1],
                        dates=dates,
                        pct=b[0],
                        lo95=lo[0],
                        hi95=hi[0],
                    )
                )
    return save(rows, "weather_conditions")


def lags():
    rows = []
    for name in ("visits", "demand"):
        d, y, w, info, cell = prepare(name)
        t = pd.date_range(d.min() - pd.Timedelta(days=5), d.max() + pd.Timedelta(days=5))
        full, _ = local_weather(
            t[(t >= "2022-12-01") & (t <= "2026-05-31")], info.lat.to_numpy(), info.lon.to_numpy()
        )
        t = t[(t >= "2022-12-01") & (t <= "2026-05-31")]
        for label in ("snowfall ≥1 mm", "minimum <0 °C", "rain ≥10 mm", "daily mean ≥20 °C"):
            v = CONDITIONS[label](full).astype(float)
            offsets = list(range(-2, 6))
            X = [
                within(
                    np.where(
                        np.isfinite(y),
                        v[np.clip(t.get_indexer(d - pd.Timedelta(days=k)), 0, None)],
                        np.nan,
                    ),
                    cell,
                    True,
                )
                for k in offsets
            ]
            b, lo, hi = fit(within(y, cell, True), X, d, [int((v.sum(1) > 0).sum())] * len(offsets))
            rows += [
                dict(outcome=name, condition=label, day=k, pct=b[i], lo95=lo[i], hi95=hi[i])
                for i, k in enumerate(offsets)
            ]
    return save(rows, "weather_lags")


def groups():
    rows = []
    for name in ("visits", "demand"):
        d, y, w, info, cell = prepare(name)
        sets = {("kind", k): info.kind.eq(k).to_numpy() for k in info.kind.dropna().unique()}
        north = info.lat.to_numpy() > np.quantile(info.lat, 2 / 3)
        south = info.lat.to_numpy() < np.quantile(info.lat, 1 / 3)
        sets |= {("place", "northern third"): north, ("place", "southern third"): south}
        if name == "visits":
            far = (
                info["tra_n20000"] + info["tra_n50000"] + info["tra_n100000"] + info["tra_ntourist"]
            )
            london = info.region.str.startswith("LONDON").to_numpy()
            sets |= {("place", "London"): london, ("place", "rest of England"): ~london}
            sets |= {
                ("travel", "most visitors from far"): (far > far.quantile(2 / 3)).to_numpy(),
                ("travel", "most visitors from near"): (far < far.quantile(1 / 3)).to_numpy(),
            }
        for (by, g), m in sets.items():
            yy = within(y[:, m], cell, True)
            for label in (
                "minimum <0 °C",
                "daily mean ≥18 °C",
                "daily mean ≥20 °C",
                "rain ≥10 mm",
                "snowfall ≥1 mm",
            ):
                x = mask(y[:, m], CONDITIONS[label]({k: v[:, m] for k, v in w.items()}))
                dates = int((np.nansum(x, 1) > 0).sum())
                if dates < 5:
                    continue
                b, lo, hi = fit(yy, [within(x, cell, True)], d, [dates])
                rows.append(
                    dict(
                        outcome=name,
                        by=by,
                        group=g,
                        condition=label,
                        places=int(m.sum()),
                        dates=dates,
                        pct=b[0],
                        lo95=lo[0],
                        hi95=hi[0],
                    )
                )
    return save(rows, "weather_groups")


def distance():
    """Do nearby places have busy days together? Correlation of daily departures by distance."""
    rows = []
    for name in ("visits", "demand"):
        d, y, w, info, cell = prepare(name)
        if name == "demand":
            k = np.isfinite(y).sum(1) >= 20
            d, y, w, cell = d[k], y[k], {a: b[k] for a, b in w.items()}, cell[k]
        lat, lon = np.radians(info.lat.to_numpy()), np.radians(info.lon.to_numpy())
        km = 6371 * np.hypot(lat[:, None] - lat, np.cos(np.radians(52.5)) * (lon[:, None] - lon))
        weekday = d.dayofweek < 5
        for design in ("calendar", "same day"):
            for what, v in (
                (name, y),
                ("temperature", np.where(np.isfinite(y), w["t_mean"], np.nan)),
            ):
                z = pd.DataFrame(within(v, cell, design == "same day")[weekday])
                c = z.corr(min_periods=60).to_numpy()
                i, j = np.triu_indices(len(info), 1)
                ok = np.isfinite(c[i, j])
                b = pd.cut(km[i, j][ok], [0, 5, 10, 25, 50, 100, 200, 600], right=False)
                s = pd.Series(c[i, j][ok]).groupby(b, observed=True).agg(["mean", "size"])
                rows += [
                    dict(
                        outcome=name,
                        series=what,
                        design=design,
                        km_from=k.left,
                        km_to=k.right,
                        correlation=r["mean"],
                        pairs=int(r["size"]),
                    )
                    for k, r in s.iterrows()
                ]
    return save(rows, "distance_correlation")


def save(rows, name):
    out = pd.DataFrame(rows)
    out.to_csv(EXPLORE / f"data/{name}.csv", index=False, float_format="%.5g")
    print(name, out.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
