"""Does the density of the surroundings explain why electricity per m2 is alike within 10 km? Check after the results.

Adds the logarithm of people per km2 within 5 km and London to the controls and refits the spatial model of kriging_skill.py.
"""

import numpy as np
import pandas as pd
from base import OUT, PRIVATE, YEARS
from gp import fit
from kriging_skill import data

n = pd.read_parquet(PRIVATE / "places_neighbourhood.parquet").set_index("site_code").density_5km
rows = []
for year in YEARS:
    d, y, X, xy, trust = data("elec", year)
    z = n.reindex(d.site_code).to_numpy()
    z = (z - z.mean()) / z.std()
    start = None
    for label, D in (
        ("controls", X),
        ("and density", np.c_[X, z]),
        ("and density and London", np.c_[X, z, d.nhs.eq("LONDON")]),
    ):
        m = fit(y, D, xy, trust, start=start, maxiter=30)
        less = fit(y, D, xy, trust, ("trust",), maxiter=30)
        p = start = m["params"]
        s = p["trust"] + p["space"] + p["noise"]
        r = dict(
            year=year,
            drift=label,
            space_pct=100 * p["space"] / s,
            trust_pct=100 * p["trust"] / s,
            range_km=3 * p["range"],
            lr_space=2 * (m["loglik"] - less["loglik"]),
        )
        if label != "controls":
            b, se = m["beta"][X.shape[1]], np.sqrt(m["beta_cov"][X.shape[1], X.shape[1]])
            r |= dict(
                density_pct=100 * np.expm1(b),
                lo95=100 * np.expm1(b - 1.96 * se),
                hi95=100 * np.expm1(b + 1.96 * se),
            )
        rows.append(r)
        print(
            {k: v if isinstance(v, str) else round(float(v), 2) for k, v in r.items()}, flush=True
        )
pd.DataFrame(rows).to_csv(OUT / "electricity_density.csv", index=False, float_format="%.4g")
