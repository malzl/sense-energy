"""Variance shares (adjusted for degrees of freedom) and profile difference by distance.

Uses the private per-site results of spatial.py. Weather share: fall in between-site variance when
every site gets the same weather. Then service group + CHP + size, then region (six NHS regions of
the study sites grouped as north, Midlands, south). Trust permutation for the distance trend.
"""

import national
import numpy as np
import pandas as pd
from profiles import HOME
from scipy.stats import rankdata
from spatial import design, km, rss

f = pd.read_csv(HOME / "private/spatial_sites.csv")
z = np.load(HOME / "private/spatial_profiles.npz")
raw, same = z["raw"].T, z["same"].T
rows = []
for name, Y0, Y in (
    ("Weekday profile", raw, same),
    ("Weekend demand", f[["weekend"]].to_numpy(), f[["weekend"]].to_numpy()),
    ("Response to cold", f[["cold"]].to_numpy(), f[["cold"]].to_numpy()),
    ("Response to heat", f[["hot"]].to_numpy(), f[["hot"]].to_numpy()),
):
    t0, t = (rss(np.ones((77, 1)), v) / 76 for v in (Y0, Y))
    left = {}
    for label, c in (
        ("controls", ["service", "chp", "size"]),
        ("region", ["service", "chp", "size", "region"]),
    ):
        X = design(f, c)
        left[label] = rss(X, Y) / (77 - np.linalg.matrix_rank(X))
    rows.append(
        dict(
            outcome=name,
            weather=100 * (1 - t / t0),
            controls=100 * (t - left["controls"]) / t0,
            region=100 * (left["controls"] - left["region"]) / t0,
            rest=100 * left["region"] / t0,
        )
    )
d = national.table("2024_25", "2024-04-01")
y = d.ly.to_numpy()[:, None]
left = [y.var(ddof=1)]
R = np.stack([(d.nhs == r).to_numpy(float) for r in sorted(d.nhs.unique())[1:]], 1)
for X in (
    national.design(d, ["temp"]),
    national.design(d, national.STEPS[3][1]),
    np.c_[national.design(d, national.STEPS[3][1]), R],
):
    left.append(rss(X, y) / (len(d) - np.linalg.matrix_rank(X)))
share = 100 * np.array([left[0] - left[1], left[1] - left[2], left[2] - left[3], left[3]]) / left[0]
rows.insert(
    0,
    dict(
        zip(
            ("outcome", "weather", "controls", "region", "rest"),
            ("Electricity per floor area", *share),
            strict=True,
        )
    ),
)
print(pd.DataFrame(rows).round(1).to_string())
pd.DataFrame(rows).to_csv(HOME / "data/spatial_shares.csv", index=False, float_format="%.5g")

p = pd.read_csv(HOME / "private/spatial_pairs.csv")
i, k = np.triu_indices(77, 1)
code, names = pd.factorize(f.trust)
other = code[i] != code[k]
q = p.groupby("group")[["raw", "adjusted"]].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
q.columns = [f"{a}_p{int(100 * b)}" for a, b in q.columns]
q["pairs"] = p.groupby("group").size()
q.reset_index().to_csv(HOME / "data/spatial_distance.csv", index=False, float_format="%.5g")
mean = f.groupby("trust")[["lat", "lon"]].mean().loc[names].to_numpy()
rng = np.random.default_rng(20261222)
for col in ("raw", "adjusted"):
    v = rankdata(p[col].to_numpy()[other])
    v = (v - v.mean()) / v.std()

    def rho(g, v=v):
        r = rankdata(km(g)[i, k][other])
        return ((r - r.mean()) / r.std() * v).mean()

    got, null = rho(f), []
    for _ in range(999):
        g = f.copy()
        g[["lat", "lon"]] += mean[rng.permutation(len(names))][code] - mean[code]
        null.append(rho(g))
    print(
        col,
        "rank correlation of profile difference with distance, other trusts",
        round(got, 3),
        "null 95%",
        np.percentile(null, [2.5, 97.5]).round(3),
        "p",
        (1 + (np.abs(null) >= abs(got)).sum()) / 1000,
    )
