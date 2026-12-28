"""Temperature paths of different detail for the same forecasts: daily means, six-hourly, hourly, and with the heat of cities.

Each path is the only weather input of Chronos-3; history and future come from the same source. Layout [run, site, half-hour from 00 UTC].

issued_6h     the issued forecast as in the comparison (six-hourly, linear between the steps)
issued_day    only its daily means
issued_city   the issued forecast plus a correction towards the 2 km model at the site, learned before February 2025
era5_day, era5_6h, era5_1h      perfect weather, ERA5 (25 km)
city_day, city_6h, city_1h      perfect weather, 2 km Met Office model (UKV)

    python temperature_paths.py          writes RAM/paths/<name>.npy
"""

import sys

import numpy as np
import pandas as pd
from rich_weather import hourly
from scenario_base import RAM, ROOT, panel
from weather_inputs import issued

sys.path.insert(0, str(ROOT / "code/scripts/hospital_places"))
OUT = RAM / "paths"
HOUR = 3600 * 10**9


def city(a):
    """Hourly temperature of the 2 km model at the 77 sites, and its first hour."""
    from urban_heat_fetch import OUT as FILES
    from urban_heat_fetch import cell

    s = pd.read_parquet(ROOT / "code/data/geo/sites_geo.parquet").drop_duplicates("site_code")
    s = s.set_index("site_code").loc[[str(k) for k in a["site"]]]
    i, j = cell(s.latitude, s.longitude)
    parts = []
    for y in range(2022, 2027):
        t = {}
        for f in sorted((FILES / "air").glob(f"year{y}_*.npz")):
            with np.load(f) as z:
                t |= {(int(p), int(q)): v for p, q, v in zip(z["i"], z["j"], z["t"], strict=True)}
        parts.append(np.stack([t[int(p), int(q)] for p, q in zip(i, j, strict=True)], 1))
    return np.concatenate(parts), pd.Timestamp("2022-04-01", tz="UTC").value


def between(x, every):
    """Values every n half-hours along the last axis -> all half-hours, linear."""
    n = every * (x.shape[-1] - 1) + 1
    k = np.arange(n) // every
    r = (np.arange(n) % every / every).astype("f4")
    return x[..., k] * (1 - r) + x[..., np.minimum(k + 1, x.shape[-1] - 1)] * r


def days(p):
    out = p.copy()
    for k in range(0, p.shape[-1], 48):
        out[..., k : k + 48] = p[..., k : k + 48].mean(-1, keepdims=True)
    return out


def perfect(a, x, start, shape):
    runs, _, steps = shape
    h = (a["wall"][0] - start) // HOUR + 24 * np.arange(runs)[:, None]
    h = h + np.arange(6 * (steps - 1) + 1)
    assert h.min() >= 0
    v = x[np.minimum(h, len(x) - 1)].transpose(0, 2, 1).astype("f4")
    late = h.max(1) >= len(x)
    v[late] = np.nan
    return v  # [run, site, hour]


def correction(a, P, U):
    """UKV minus issued forecast, by site and hour of the day: level, season and slope in temperature. Day-ahead values of the estimation period only."""
    tr, te = a["split"][:2] // 48
    runs, sites, n = P.shape
    day = pd.to_datetime(a["wall"][::48])[:runs].dayofyear.to_numpy()
    c = 2 * np.pi * day / 365.25
    out = P.copy()
    est = np.arange(tr, te - 2)
    err = []
    for h in range(48):
        x = P[est][:, :, 48 + h]
        y = U[est][:, :, 48 + h] - x
        mean = x.mean(0)
        for s in range(sites):

            def design(t, cc):
                return np.stack([np.ones_like(t), np.cos(cc), np.sin(cc), (t - mean[s]) / 6], -1)  # noqa: B023

            A = design(x[:, s], c[est])
            b = np.linalg.solve(A.T @ A + np.diag([0, 5.0, 5.0, 5.0]), A.T @ y[:, s])
            err.append((y[:, s].std(), (y[:, s] - A @ b).std()))
            at = np.arange(h, n, 48)
            out[:, s, at] = P[:, s, at] + design(P[:, s, at], np.repeat(c[:, None], len(at), 1)) @ b
    e = np.sqrt((np.array(err) ** 2).mean(0))
    print(
        "UKV minus issued, day ahead: spread",
        e[0].round(2),
        "deg C, after the correction",
        e[1].round(2),
    )
    return out.astype("f4")


def main():
    a = panel()
    OUT.mkdir(exist_ok=True, mode=0o700)
    T, _ = issued()
    P = between(T.astype("f4"), 12)
    new = {"issued_6h": P, "issued_day": days(P)}
    x, start = hourly(a)
    u, first = city(a)
    print(
        "UKV minus ERA5 at the sites, deg C:",
        np.round(
            np.nanmean(u[(start - first) // HOUR :][: len(x["temp"])] - x["temp"][: len(u)]), 2
        ),
    )
    for name, v, s in (("era5", x["temp"], start), ("city", u, first)):
        one = perfect(a, v, s, T.shape)
        new[f"{name}_1h"], new[f"{name}_6h"] = between(one, 2), between(one[..., ::6], 12)
        new[f"{name}_day"] = days(new[f"{name}_1h"])
    new["issued_city"] = correction(a, P, new["city_1h"])
    b = a["anchors"]
    r = (((a["utc"] - a["wall"][0]) // (HOUR // 2) - 16) // 48)[b]
    te = new["city_1h"][r]
    for k, v in new.items():
        assert v.shape == P.shape and np.isfinite(v[r]).all(), k
        print(
            f"{k:12s} error against UKV on the test issues: {np.sqrt(((v[r] - te) ** 2).mean()):.2f} deg C, bias {(v[r] - te).mean():+.2f}"
        )
        np.save(OUT / f"{k}.npy", v.astype("f4"))


if __name__ == "__main__":
    main()
