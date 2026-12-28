"""Demand by daily mean temperature in the northern and southern thirds of the study sites.

Same latitude groups as hospital_profiles/paper_geography.py. Ordinary weekdays June 2023 to
8 May 2026, demand as % of each site's weekday mean, ERA5 daily mean temperature in 3 degree bins.
Two versions: sites as they are, and the same mix of services (11, 26 and 40 of 77 sites) in both
groups. Bands: 95% of 999 exponential reweightings of trusts. Writes data/latitude_temperature.csv.
"""

import numpy as np
import pandas as pd
from profiles import HOME, MIN_DAYS, MIN_SHARE, demand, load, roster, weather

EDGES = np.arange(-1.5, 26, 3.0)
MIX = np.array([11, 26, 40]) / 77


def main():
    a = load("main")
    r = pd.read_csv(HOME.parents[4] / "hospital_forecast_v2/roster.csv").sort_values("j")
    assert r.site.tolist() == roster()
    band = pd.qcut(a["coords"][:77, 0], 3, labels=["southern", "middle", "northern"]).astype(str)
    code, trusts = pd.factorize(r.trust)
    dates, y, service = demand()
    day = (100 * y / np.nanmean(y, (0, 1))).mean(1)
    t = weather(roster())["temperature"].reindex(dates).to_numpy()
    cell, mid = np.digitize(t, EDGES) - 1, (EDGES[:-1] + EDGES[1:]) / 2
    site = np.full((len(mid), 77), np.nan)
    for i in range(len(mid)):
        m = np.isfinite(day) & (cell == i)
        site[i] = np.where(m.sum(0) >= MIN_DAYS, np.nanmean(np.where(m, day, np.nan), 0), np.nan)
    rng = np.random.default_rng(20261222)
    draws = np.r_[[np.ones(77)], rng.exponential(size=(999, len(trusts)))[:, code]]
    print(pd.crosstab(band, service))

    def mean(v, w):
        ok = np.isfinite(v)
        return (w[:, ok] @ v[ok]) / w[:, ok].sum(1)

    rows = []
    for g in ("southern", "middle", "northern"):
        m = band == g
        for i, c in enumerate(mid):
            v = np.where(m, site[i], np.nan)
            if np.isfinite(v[m]).mean() < MIN_SHARE:
                continue
            parts = [np.where(service == s, v, np.nan) for s in range(3)]
            for name, z in (
                ("observed", mean(v, draws)),
                ("same services", sum(k * mean(p, draws) for k, p in zip(MIX, parts, strict=True))),
            ):
                lo, hi = np.percentile(z[1:], [2.5, 97.5])
                rows.append(
                    dict(
                        band=g,
                        version=name,
                        temperature=c,
                        mean=z[0],
                        low=lo,
                        high=hi,
                        sites=int(np.isfinite(v).sum()),
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(HOME / "data/latitude_temperature.csv", index=False, float_format="%.6g")
    print(
        d.pivot_table(index=["version", "band"], columns="temperature", values="mean")
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()
