"""Rain and irradiance in the meter readings: demand on the wettest, darkest and brightest 5% of days.

Daily demand (% of the mean demand of the site) with one curve for temperature, the temperature of the day before, humidity and wind held fixed, compared within
site, month of the record and kind of day. A day is wet (dark, bright) if its rain (irradiance) is among the most extreme 5% of its
calendar month at the site. Rain and irradiance enter together, and also one at a time. Bank holidays and the turn of the year are left out.
Intervals: bootstrap of fortnights.

    python rain_and_light.py       writes rain_and_light.csv (groups only)
"""

import numpy as np
import pandas as pd
from response import ci, curve, fit, within
from rich_weather import hourly, issued
from scenario_base import GROUPS, HALF, HOME, panel
from sites import daily

SEASONS = {"summer": (6, 7, 8), "winter": (12, 1, 2), "year": tuple(range(1, 13))}


def main():
    a = panel()
    day, use, kind, T, y = daily(a)
    x, start = hourly(a)
    n, first = len(day), (a["utc"][0] - start) // (2 * HALF)
    d = {
        k: x[k][first : first + 24 * n].reshape(n, 24, 77)
        for k in ("sun_mean", "rain_mean", "humidity_mean", "wind_mean")
    }
    sun, rain, humid, wind = (
        d["sun_mean"].mean(1),
        d["rain_mean"].sum(1),
        d["humidity_mean"].mean(1),
        d["wind_mean"].mean(1),
    )
    X, before = T.mean(1), np.roll(T.mean(1), 1, axis=0)
    wet, dark, bright = (np.zeros((n, 77)) for _ in range(3))
    for m in range(1, 13):
        k = np.flatnonzero(day.month == m)
        wet[k] = rain[k] > np.nanpercentile(rain[k], 95, axis=0)
        dark[k] = sun[k] < np.nanpercentile(sun[k], 5, axis=0)
        bright[k] = sun[k] > np.nanpercentile(sun[k], 95, axis=0)
    code, rows = ((day.year * 100 + day.month) * 10 + kind).to_numpy(), []
    for outcome, v in (("mean", y.mean(1)), ("peak", y.max(1))):
        for season, months in SEASONS.items():
            u = np.flatnonzero(use & np.isin(day.month, months))
            for g in (-1, 0, 1, 2):
                j = np.flatnonzero((a["service"] == g) | (g < 0))
                at = np.ix_(u, j)
                z = v[at].ravel().astype(float)
                keep = np.c_[
                    curve(X[at].ravel()), before[at].ravel(), humid[at].ravel(), wind[at].ravel()
                ]
                c = (j[None] * 10**7 + code[u][:, None]).ravel()
                b = np.repeat(u[:, None] // 14, len(j), 1).ravel()
                sets = {
                    "together": [
                        ("wettest 5%", wet),
                        ("darkest 5%", dark),
                        ("brightest 5%", bright),
                    ],
                    "rain alone": [("wettest 5%", wet)],
                    "irradiance alone": [("darkest 5%", dark), ("brightest 5%", bright)],
                }
                for how, terms in sets.items():
                    q = np.c_[np.stack([t[at].ravel() for _, t in terms], -1), keep]
                    ok = np.isfinite(z) & np.isfinite(q).all(1)
                    cell = pd.factorize(c[ok])[0]
                    q = within(q[ok], cell)
                    q = q[:, q.std(0) > 1e-6]
                    beta, boot = fit(q, within(z[ok], cell)[:, None], b[ok])
                    for i, (name, t) in enumerate(terms):
                        rows.append(
                            (
                                outcome,
                                season,
                                "All sites" if g < 0 else GROUPS[g],
                                how,
                                name,
                                beta[i, 0],
                                *ci(boot[:, i, 0]),
                                int(t[at].ravel()[ok].sum()),
                            )
                        )
    t = pd.DataFrame(
        rows,
        columns=["outcome", "season", "group", "terms", "days", "change", "lo", "hi", "site_days"],
    )
    t.to_csv(HOME / "rain_and_light.csv", index=False)
    s = t[t.outcome.eq("mean")].assign(
        v=lambda d: [
            f"{c:+.1f} [{lo:+.1f},{h:+.1f}]" for c, lo, h in zip(d.change, d.lo, d.hi, strict=False)
        ]
    )
    pd.set_option("display.width", 220)
    print(s.pivot(index=["season", "group"], columns=["terms", "days"], values="v").to_string())


if __name__ == "__main__":
    assert issued
    main()
