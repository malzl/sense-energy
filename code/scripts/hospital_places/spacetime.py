# ruff: noqa: B023
"""Do hospitals share shocks that calendar and temperature do not explain, and does a neighbour show them first?

    python spacetime.py correlation    residual demand between sites by distance and time lag
    python spacetime.py together       what the shared part means for the total of all sites
    python spacetime.py forecast       does the residual of other sites improve the residual forecast of a site?

Estimation period only (1 June 2023 to 30 January 2025), half-hours, demand in % of the site mean. Residual = demand minus
half-hour by type of day, yearly cycle by three-hour block, and warmth and cold (hour and day mean) by three-hour block.
Bank holidays and 21 December to 4 January are left out. "Also sunshine and wind" adds irradiance (hour and day mean), wind
and rain of the day. Values are cut at five robust standard deviations.

Forecast: the residual model and the weights are fitted to 1 June 2023 to 31 August 2024 and judged on 1 September 2024 to
30 January 2025. For a delay L the own meter is known until t - L.
  own          own residual at t - L, mean of the day before t - L, same half-hour one week before (if known)
  +past        also the residuals of other sites until t - L (same moment as the own meter)
  +now         also the residuals of other sites at t (the own meter is late, the others are not)
Other sites: mean of the own trust, mean of other trusts weighted with exp(-km / 30), mean of all other trusts. A check uses
only sites of other trusts more than 100 km away.
Intervals: exponential weights on trusts and on weeks.
"""

import sys

import numpy as np
import pandas as pd
from base import HOME, OUT, PRIVATE, era5_days, metric
from gp import distance

LAGS = np.array([0, 1, 2, 4, 6, 12, 24, 48, 96, 144, 336])  # half-hours
EDGES = np.array([0, 5, 15, 30, 60, 100, 150, 220, 400])
PARTS = ("temperature", "also sunshine and wind")


def inputs():
    from grid import load

    a = load("main")
    i0, i1 = a["split"][:2]
    n = (i1 - i0) // 48
    wall = pd.DatetimeIndex(a["wall"][i0 : i0 + 48 * n])
    y = (100 * a["y"][i0 : i0 + 48 * n, :77] / a["scale"][:77]).astype(float)
    with np.load(PRIVATE / "era5_sites.npz") as f:
        h = (a["utc"][i0 : i0 + 48 * n] - f["start"]) / 3.6e12
        k = np.floor(h).astype(int)
        w = (h - k)[:, None]
        t, sun = (f[v][k] * (1 - w) + f[v][k + 1] * w for v in ("t", "sun"))
    lat, lon = a["coords"][:77].T
    wind, rain = (
        era5_days(lat, lon, wall[0].normalize(), wall[-1].normalize(), v)[1]
        for v in ("wind", "precip")
    )
    day = wall.normalize()
    month, dom = day.month, day.day
    skip = (
        (a["holiday"][i0 : i0 + 48 * n] > 0)
        | ((month == 12) & (dom >= 21))
        | ((month == 1) & (dom <= 4))
    )
    y[np.asarray(skip)] = np.nan
    trust = pd.factorize(
        pd.read_csv(HOME.parents[2] / "hospital_forecast_v2/roster.csv").sort_values("j").trust
    )[0]
    print("half-hours", len(y), wall[0], wall[-1], "share known", np.isfinite(y).mean().round(3))
    return dict(
        y=y,
        wall=wall,
        t=t,
        sun=sun,
        wind=np.repeat(wind, 48, 0),
        rain=np.repeat(rain, 48, 0),
        trust=trust,
        xy=metric(lat, lon),
    )


def residuals(d, part, fit_until=None, scales=False):
    n, S = d["y"].shape
    slot = np.tile(np.arange(48), n // 48)
    kind = np.maximum(d["wall"].weekday.to_numpy() - 4, 0)
    block = slot // 6
    angle = 2 * np.pi * d["wall"].dayofyear.to_numpy() / 365.25
    B = np.eye(8)[block]
    mean = lambda v: np.repeat(v.reshape(-1, 48).mean(1), 48)  # noqa: E731
    fixed = [
        np.eye(144)[slot + 48 * kind],
        *[B * f(k * angle)[:, None] for k in (1, 2) for f in (np.sin, np.cos)],
    ]
    out, spread = np.full((n, S), np.nan), np.empty(S)
    use = np.ones(n, bool) if fit_until is None else np.asarray(d["wall"] < fit_until)
    for j in range(S):
        t = d["t"][:, j]
        v = [
            np.maximum(12 - t, 0),
            np.maximum(t - 16, 0),
            np.maximum(12 - mean(t), 0),
            np.maximum(mean(t) - 16, 0),
        ]
        if part != PARTS[0]:
            s = d["sun"][:, j]
            v += [s / 100, mean(s) / 100, d["wind"][:, j], np.sqrt(d["rain"][:, j])]
        X = np.concatenate([*fixed, *[B * x[:, None] for x in v]], 1)
        ok = np.isfinite(d["y"][:, j])
        A = X[ok & use]
        b = np.linalg.solve(A.T @ A + 1e-3 * np.eye(X.shape[1]), A.T @ d["y"][ok & use, j])
        r = d["y"][:, j] - X @ b
        s = 1.4826 * np.nanmedian(np.abs(r[use] - np.nanmedian(r[use])))
        out[:, j], spread[j] = np.clip(r / s, -5, 5), s
    return (out, spread) if scales else out


def correlation():
    d = inputs()
    H, trust = distance(d["xy"], d["xy"]), d["trust"]
    rng = np.random.default_rng(20261227)
    W = np.r_[[np.ones(77)], rng.exponential(size=(1999, trust.max() + 1))[:, trust]]
    i, j = np.where(~np.eye(77, dtype=bool))
    same = trust[i] == trust[j]
    rows, fits = [], []
    for part in PARTS:
        r = residuals(d, part)
        r -= np.nanmean(r, 0)
        ok = np.isfinite(r)
        z = np.where(ok, r, 0)
        sd = np.sqrt((z**2).sum(0) / ok.sum(0))
        for scale in ("half-hour", "day"):
            if scale == "day":
                q = np.where(ok, r, np.nan).reshape(-1, 48, 77)
                full = ok.reshape(-1, 48, 77).sum(1) >= 40
                q = np.where(full, np.nanmean(q, 1), np.nan)
                ok, z = np.isfinite(q), np.where(np.isfinite(q), q, 0)
                sd = np.sqrt((z**2).sum(0) / ok.sum(0))
            lags = LAGS if scale == "half-hour" else np.array([0, 1, 2, 3, 7])
            for lag in lags:
                # the site i at t against the site j at t - lag
                n = ok[lag:].T.astype(float) @ ok[: len(ok) - lag].astype(float)
                C = (z[lag:].T @ z[: len(z) - lag]) / np.maximum(n, 1) / sd[:, None] / sd[None]
                own = np.diag(C)
                v = (W @ own) / W.sum(1)
                base = dict(
                    weather=part,
                    scale=scale,
                    lag_hours=lag / 2 if scale == "half-hour" else 24 * lag,
                )
                rows.append(
                    base
                    | dict(
                        pair="same site",
                        km_from=0,
                        km_to=0,
                        km=0,
                        pairs=77,
                        correlation=v[0],
                        lo95=np.percentile(v[1:], 2.5),
                        hi95=np.percentile(v[1:], 97.5),
                    )
                )
                c, h = C[i, j], H[i, j]
                P = W[:, i] * W[:, j]
                for pair, m in (("same trust", same), ("other trust", ~same)):
                    for lo, hi in ([(0, 400)] if pair == "same trust" else []) + list(
                        zip(EDGES, EDGES[1:], strict=False)
                    ):
                        o = m & (h >= lo) & (h < hi)
                        if o.sum() < 20:
                            continue
                        v = (P[:, o] @ c[o]) / P[:, o].sum(1)
                        rows.append(
                            base
                            | dict(
                                pair=pair,
                                km_from=lo,
                                km_to=hi,
                                km=h[o].mean(),
                                pairs=int(o.sum() // 2),
                                correlation=v[0],
                                lo95=np.nanpercentile(v[1:], 2.5),
                                hi95=np.nanpercentile(v[1:], 97.5),
                            )
                        )
                if (
                    lag == 0
                ):  # level that all share, part that fades with distance, and the extra of the own trust
                    best = None
                    for rho in np.geomspace(3, 300, 40):
                        X = np.c_[np.ones(len(c)), np.exp(-h / rho), same]
                        A = np.einsum("bi,ij,ik->bjk", P, X, X, optimize=True) + 1e-9 * np.eye(3)
                        b = np.linalg.solve(A, (P @ (X * c[:, None]))[..., None])[..., 0]
                        e = np.stack([(P * (c - b @ X.T) ** 2).sum(1)], 0)[0]
                        if best is None:
                            best = [e, b, np.full(len(e), rho)]
                        k = e < best[0]
                        best = [
                            np.where(k, e, best[0]),
                            np.where(k[:, None], b, best[1]),
                            np.where(k, rho, best[2]),
                        ]
                    for name, v in zip(
                        (
                            "shared by all",
                            "fades with distance",
                            "extra within a trust",
                            "range_km",
                        ),
                        (*best[1].T, 3 * best[2]),
                        strict=True,
                    ):
                        fits.append(
                            base
                            | dict(
                                part=name,
                                estimate=v[0],
                                lo95=np.percentile(v[1:], 2.5),
                                hi95=np.percentile(v[1:], 97.5),
                            )
                        )
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "residual_correlation.csv", index=False, float_format="%.4g")
    f = pd.DataFrame(fits)
    f.to_csv(OUT / "residual_correlation_parts.csv", index=False, float_format="%.4g")
    print(f.round(3).to_string())
    s = o[o.lag_hours.isin([0, 1, 24, 168])]
    print(
        s.pivot_table(
            index=["weather", "scale", "pair", "km_from"], columns="lag_hours", values="correlation"
        )
        .round(3)
        .to_string()
    )


def together():
    """How much more the total of all sites varies than it would if the residuals of the sites were independent.

    Days with at least 60 sites known, missing sites set to zero. Equal weights: each site in units of its own s.d.
    Demand weights: each site in kWh. Intervals: weeks resampled.
    """
    d = inputs()
    from grid import load

    a = load("main")
    size = a["scale"][:77]
    rows, rng = [], np.random.default_rng(20261227)
    for part in PARTS:
        r, spread = residuals(d, part, scales=True)
        q = r.reshape(-1, 48, 77)
        day = np.where(np.isfinite(q).sum(1) >= 40, np.nanmean(q, 1), np.nan)
        keep = np.isfinite(day).sum(1) >= 60
        week = np.arange(len(day))[keep] // 7
        z = day[keep] - np.nanmean(day[keep], 0)
        z = np.where(np.isfinite(z), z, 0)
        sd = z.std(0)
        for label, w in (("equal weights", 1 / sd), ("demand weights", spread * size)):
            v = z * w
            u, code = np.unique(week, return_inverse=True)
            W = np.r_[[np.ones(len(u))], rng.exponential(size=(1999, len(u)))][:, code]
            ratio = (W @ v.sum(1) ** 2) / (W @ (v**2).sum(1))
            for k, x in (
                ("variance ratio", ratio),
                ("shared part of the variance of the total (%)", 100 * (1 - 1 / ratio)),
            ):
                rows.append(
                    dict(
                        weather=part,
                        weights=label,
                        measure=k,
                        days=int(keep.sum()),
                        estimate=x[0],
                        lo95=np.percentile(x[1:], 2.5),
                        hi95=np.percentile(x[1:], 97.5),
                    )
                )
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "residual_total.csv", index=False, float_format="%.4g")
    print(o.round(2).to_string())


def forecast():
    d = inputs()
    H, trust = distance(d["xy"], d["xy"]), d["trust"]
    cut = pd.Timestamp("2024-09-01")
    same = (trust[:, None] == trust[None]) & ~np.eye(77, dtype=bool)
    other = trust[:, None] != trust[None]
    weights = dict(
        trust=same.astype(float),
        near=other * np.exp(-H / 30),
        all=other.astype(float),
        far=(other & (H > 100)).astype(float),
    )
    rng = np.random.default_rng(20261227)
    rows = []
    for part in PARTS:
        half = residuals(d, part, cut)
        for scale in ("half-hour", "day"):
            r = half
            wall = d["wall"]
            if scale == "day":
                q = half.reshape(-1, 48, 77)
                r = np.where(np.isfinite(q).sum(1) >= 40, np.nanmean(q, 1), np.nan)
                wall = wall[::48]
            step = 48 if scale == "half-hour" else 1
            ok = np.isfinite(r)
            z = np.where(ok, r, 0)
            # averages over other sites at each moment, with the known sites only
            M = {
                k: (z @ w.T) / np.maximum(ok @ w.T, 1e-9) * ((ok @ w.T) > 0)
                for k, w in weights.items()
            }
            c = np.cumsum(np.r_[np.zeros((1, 77)), z], 0)
            n = np.cumsum(np.r_[np.zeros((1, 77)), ok], 0)
            back = np.arange(len(r))
            daymean = lambda c, n, L: (  # noqa: E731
                (c[np.maximum(back + 1 - L, 0)] - c[np.maximum(back + 1 - L - step, 0)])  # noqa: B023
                / np.maximum(  # noqa: B023, E731
                    n[np.maximum(back + 1 - L, 0)] - n[np.maximum(back + 1 - L - step, 0)],
                    1,  # noqa: B023
                )
            )  # noqa: B023
            shift = lambda v, L: np.r_[np.zeros((L, 77)), v[: len(v) - L]]  # noqa: E731
            train, test = np.asarray(wall < cut), np.asarray(wall >= cut)
            week = np.arange(len(r)) // (7 * step)
            delays = (1, 2, 6, 12, 24, 48, 96, 336) if scale == "half-hour" else (1, 2, 7)
            for L in delays:
                own = [shift(z, L), daymean(c, n, L), shift(z, max(7 * step, L))]
                past = [shift(m, L) for m in M.values()]
                pastday = []
                for m in M.values():
                    cm = np.cumsum(np.r_[np.zeros((1, 77)), m], 0)
                    pastday.append(daymean(cm, np.arange(len(r) + 1)[:, None] * np.ones(77), L))
                now = list(M.values())
                far, farday, farnow = past.pop(), pastday.pop(), now.pop()
                sets = {
                    "own +now, over 100 km only": own + [far, farday, farnow],
                    "own": own,
                    "own +past": own + past + pastday,
                    "own +now": own + past + pastday + now,
                    "own +now, other trusts only": own
                    + [past[1], past[2], pastday[1], pastday[2], now[1], now[2]],
                    "own +now, own trust only": own + [past[0], pastday[0], now[0]],
                }
                err = {}
                for label, F in sets.items():
                    e = np.full((test.sum(), 77), np.nan)
                    for j in range(77):
                        X = np.stack([np.ones(len(r)), *[f[:, j] for f in F]], 1)
                        o = ok[:, j] & train & (back >= 8 * step)
                        A = X[o]
                        b = np.linalg.solve(
                            A.T @ A + 5.0 * step / 4 * np.eye(X.shape[1]), A.T @ r[o, j]
                        )
                        e[:, j] = r[test, j] - X[test] @ b
                    err[label] = e
                zero = r[test]
                w0 = week[test]
                nw = w0.max() - w0.min() + 1
                WT = np.r_[[np.ones(77)], rng.exponential(size=(999, trust.max() + 1))[:, trust]]
                WW = np.r_[[np.ones(nw)], rng.exponential(size=(999, nw))]

                def total(e):
                    s = np.zeros((nw, 77))  # noqa: B023
                    np.add.at(s, w0 - w0.min(), np.where(np.isfinite(e), e**2, 0))  # noqa: B023
                    return np.einsum(
                        "bw,wj,bj->b",
                        WW,
                        s / np.nansum(np.isfinite(zero), 0),
                        WT,
                        optimize=True,  # noqa: B023
                    )  # noqa: B023

                T = {k: total(e) for k, e in err.items()} | {"nothing": total(zero)}
                for label in err:
                    for against in ("nothing", "own"):
                        if label == against:
                            continue
                        v = 100 * (1 - T[label] / T[against])
                        rows.append(
                            dict(
                                weather=part,
                                scale=scale,
                                delay_hours=L / 2 if scale == "half-hour" else 24 * L,
                                model=label,
                                against=against,
                                sites=77,
                                weeks=nw,
                                estimate=v[0],
                                lo95=np.percentile(v[1:], 2.5),
                                hi95=np.percentile(v[1:], 97.5),
                            )
                        )
            print(part, scale, flush=True)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "residual_forecast.csv", index=False, float_format="%.4g")
    print(o[o.against.eq("own") | o.model.eq("own")].round(2).to_string())


if __name__ == "__main__":
    {"correlation": correlation, "together": together, "forecast": forecast}[sys.argv[1]]()
