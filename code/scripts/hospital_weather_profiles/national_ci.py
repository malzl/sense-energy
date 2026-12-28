"""Regional differences in electricity per floor area with 95% intervals (trusts reweighted).

Difference of each NHS region from the mean of all sites, before controls and after site type,
size, age, CHP and temperature. 999 exponential weights on trusts; each draw refits the controls.
"""

import numpy as np
import pandas as pd
from national import STEPS, design, table
from profiles import HOME

rng, rows = np.random.default_rng(20261222), []
for year, start in (("2024_25", "2024-04-01"), ("2025_26", "2025-04-01")):
    d = table(year, start)
    y, names = d.ly.to_numpy(), sorted(d.nhs.unique())
    code, trusts = pd.factorize(d.trust_code)
    R = np.stack([(d.nhs == r).to_numpy(float) for r in names], 1)
    for label, controls in (STEPS[0], STEPS[2], STEPS[3]):
        X = design(d, controls)[:, 1:]

        def effect(w, X=X, R=R, y=y, n=7):
            Z = np.c_[R, X]
            b = np.linalg.solve(
                (Z * w[:, None]).T @ Z + 1e-9 * np.eye(Z.shape[1]), (Z * w[:, None]).T @ y
            )[:n]
            return b - (w @ R / w.sum()) @ b

        got = effect(np.ones(len(d)))
        draws = np.stack([effect(rng.exponential(size=len(trusts))[code]) for _ in range(999)])
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        for k, r in enumerate(names):
            m = R[:, k] > 0
            rows.append(
                dict(
                    year=year,
                    controls=label,
                    region=r,
                    sites=int(m.sum()),
                    trusts=d.trust_code[m].nunique(),
                    **{
                        n: 100 * (np.exp(v[k]) - 1)
                        for n, v in (("pct", got), ("lo95", lo), ("hi95", hi))
                    },
                )
            )
        i = names.index("LONDON")
        rest = np.delete(np.arange(7), i)
        s = draws[:, rest].mean(1)
        north = [k for k, r in enumerate(names) if r.startswith("NORTH")]
        south = [k for k, r in enumerate(names) if r.startswith(("SOUTH", "EAST"))]
        gap = draws[:, north].mean(1) - draws[:, south].mean(1)
        print(
            year,
            label,
            "London vs rest %",
            np.round(
                100
                * np.expm1(
                    [got[i] - got[rest].mean(), *np.percentile(draws[:, i] - s, [2.5, 97.5])]
                ),
                1,
            ),
            "north vs south without London %",
            np.round(
                100
                * np.expm1(
                    [got[north].mean() - got[south].mean(), *np.percentile(gap, [2.5, 97.5])]
                ),
                1,
            ),
        )
o = pd.DataFrame(rows)
o.to_csv(HOME / "data/national_ci.csv", index=False, float_format="%.6g")
print(o[o.controls != "size, age and CHP"].round(1).to_string())
