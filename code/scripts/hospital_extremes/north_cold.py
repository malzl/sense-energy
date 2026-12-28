"""Do sites in northern England react less to cold than sites in the south, as all six models suggest for early spring 2018?
1. How strong was the cold there, against the weather of the test period on the same dates?
2. Measured rise of demand per degree colder (same site, month and kind of day), November to March of the test period.
Difference north minus south with clinical group and CHP held fixed, 95% interval from trusts. Exploratory, 28 December 2026.

    python north_cold.py        writes north_cold.csv
"""

import numpy as np
import pandas as pd
from outside_range import frame, observed, panel, weather, windows
from place_contrasts import contrast, traits
from scenario_base import HOME

a = panel()
f, rows = frame(a), []
(sets, g, chp), trust = traits(a), pd.factorize(a["trust"])[0]
on, use = sets["north"]
w = np.vstack(
    [np.ones(trust.max() + 1), np.random.default_rng(4).exponential(size=(2000, trust.max() + 1))]
)
T0, Tr, y = (
    windows(a, weather("issued")["temp"]),
    windows(a, weather("realised")["temp"]),
    observed(a)[0],
)


def add(name, v):
    d, n, m = contrast(v, on, use, [g == 0, g == 1, chp], trust, w)
    rows.append(
        (
            name,
            m,
            n - m,
            np.nanmean(v[on]),
            np.nanmean(v[use & ~on]),
            d[0],
            *np.nanpercentile(d[1:], [2.5, 97.5]),
        )
    )


for n, months in (("c2018", (2, 3)), ("w2010", (12, 1, 2))):
    T1 = windows(a, weather(n)["temp"])
    inside = np.isin(f["month"], months) & np.isfinite(T1)
    cut = np.nanquantile(
        np.where(inside, T1, np.nan).transpose(1, 0, 2).reshape(77, -1), 0.05, axis=1
    )[None, :, None]
    e = inside & (cut > T1)
    add(f"{n}: temperature on the coldest days", np.nanmean(np.where(e, T1, np.nan), (0, 2)))
    add(f"{n}: change of temperature", np.nanmean(np.where(e, T1 - T0, np.nan), (0, 2)))
k = (
    np.isin(f["month"], (11, 12, 1, 2, 3))
    & f["use"]
    & np.isfinite(y)
    & np.isfinite(Tr)
    & (f["lead"] == 0)
)
d = pd.DataFrame(
    dict(s=f["site"][k], c=(f["site"] * 100000 + f["code"] % 100000)[k], y=y[k], t=Tr[k])
)
d[["y", "t"]] -= d.groupby("c")[["y", "t"]].transform("mean")
slope = d.assign(a=-d.y * d.t, b=d.t**2).groupby("s")[["a", "b"]].sum()
add("measured rise per deg C colder", (slope.a / slope.b).reindex(range(77)).to_numpy())
# Few trusts: how often does a random choice of as many trusts give a median at least as low (clinical group removed)?
x = (slope.a / slope.b).reindex(range(77)).to_numpy()
x = x - pd.Series(x).groupby(g).transform("median").to_numpy()
rng, among, few = np.random.default_rng(1), np.unique(trust[use]), np.unique(trust[on]).size


def gap(z):
    return np.median(x[z & use]) - np.median(x[use & ~z])


p = np.mean([gap(np.isin(trust, rng.choice(among, few, False))) <= gap(on) for _ in range(4000)])
rows.append(
    (
        "trusts, and p value of a random choice of trusts",
        few,
        among.size - few,
        np.nan,
        np.nan,
        p,
        np.nan,
        np.nan,
    )
)
t = pd.DataFrame(
    rows,
    columns=["quantity", "north_sites", "south_sites", "north", "south", "difference", "lo", "hi"],
)
t.to_csv(HOME / "north_cold.csv", index=False)
print(t.round(2).to_string())
