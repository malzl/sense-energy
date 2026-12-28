"""How much of each weather pattern in Fig. 5a-d remains at the same time of year and temperature?

Daily mean demand on ordinary weekdays, one regression per site: weather groups (nearest whole
standard deviation, as in profiles.py) plus month-by-year terms and, except for temperature
itself, a flexible curve in daily mean temperature (linear pieces at 5, 10, 15 and 20 C).
Coefficients are differences from the group at the mean, in % of the site's mean, averaged over
sites. Intervals: 1,999 draws of exponential weights on 14-day blocks shared by all sites.
"""

import numpy as np
import pandas as pd
from profiles import GROUPS, HOME, MIN_DAYS, demand, roster, weather

np.seterr(all="ignore")
dates, y, service = demand()
tables = {k: v.reindex(dates).to_numpy() for k, v in weather(roster()).items()}
day = 100 * y.mean(1) / np.nanmean(y, (0, 1))
month = dates.year * 12 + dates.month
season = (month.to_numpy()[:, None] == np.unique(month)[None]).astype(float)
block = np.arange(len(dates)) // 14
rng = np.random.default_rng(20261222)
weights = rng.exponential(size=(1999, block.max() + 1))
rows = []
for name, x in tables.items():
    z = np.rint((x - x.mean(0)) / x.std(0)).clip(-3, 3)
    keep = [
        k
        for k in range(-3, 4)
        if k and ((z == k) & np.isfinite(day)).sum(0).__ge__(MIN_DAYS).mean() >= 0.8
    ]
    for adjust in ("none", "season", "season and temperature"):
        if name == "temperature" and adjust.endswith("temperature"):
            continue
        est, draws = np.full((77, len(keep)), np.nan), np.full((1999, 77, len(keep)), np.nan)
        for j in range(77):
            ok = np.isfinite(day[:, j]) & (np.isin(z[:, j], [0, *keep]))
            cols = [(z[:, j] == k).astype(float) for k in keep]
            base = [np.ones(len(dates))] if adjust == "none" else list(season.T)
            if adjust.endswith("temperature"):
                t = tables["temperature"][:, j]
                base += [t, *(np.maximum(t - c, 0) for c in (5, 10, 15, 20))]
            m = np.column_stack(cols + base)[ok]
            use = np.abs(m).sum(0) > 0
            v = day[ok, j]
            b = np.linalg.lstsq(m[:, use], v, rcond=None)[0]
            got = use[: len(keep)]
            est[j, got] = b[: got.sum()]
            # one-step bootstrap from the score contributions of each block
            e = v - m[:, use] @ b
            h = np.linalg.pinv(m[:, use].T @ m[:, use])[: got.sum()]
            s = np.zeros((block.max() + 1, use.sum()))
            np.add.at(s, block[ok], m[:, use] * e[:, None])
            draws[:, j, got] = b[: got.sum()] + (weights - 1) @ s @ h.T
        for g, members in GROUPS.items():
            i = np.isin(service, members)
            lo, hi = np.nanpercentile(np.nanmean(draws[:, i], 1), [2.5, 97.5], axis=0)
            for c, k in enumerate(keep):
                rows.append(
                    dict(
                        variable=name,
                        group=g,
                        adjusted_for=adjust,
                        sd=k,
                        difference_pp=np.nanmean(est[i, c]),
                        lo95=lo[c],
                        hi95=hi[c],
                        sites=int(np.isfinite(est[i, c]).sum()),
                    )
                )
d = pd.DataFrame(rows)
d.to_csv(HOME / "data/adjusted.csv", index=False, float_format="%.6g")
d["text"] = [
    f"{a:.1f} [{b:.1f}, {c:.1f}]" for a, b, c in zip(d.difference_pp, d.lo95, d.hi95, strict=True)
]
print(d.pivot(index=["variable", "group", "adjusted_for"], columns="sd", values="text").to_string())
