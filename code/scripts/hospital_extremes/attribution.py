"""Share of the demand increase on the hottest days of summer 2026 that comes from the warming since 1950 to 1969.

Factual: temperatures of summer 2026. Counterfactual: the same summer without this warming, on all days. For both, demand on
the hottest 5% of days minus demand on the other days of the same site, month and type of day, from the curve of the readings.
summers.py gives the change on the hottest days alone, which is larger, because the other days would have been cooler too.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from climate import Q, cells
from counterfactual import table
from response import ci, curve
from scenario_base import HOME, RAM, four, panel
from summer_2026 import summer
from summers import GROUPS, coefficients, early, monthly, pooled


def main():
    a = panel()
    grp = four(a)
    _, d = table(a)
    valid = d["use"] & np.isfinite(d["T"]) & np.isfinite(d["y"])
    _, n = summer(a)
    T, mon = n["T"], n["month"][:, 0]
    hot = np.quantile(T, 0.95, axis=0) < T
    ij = cells(a)
    level = pd.read_csv(RAM / "warming_levels.csv").pivot(
        index="model", columns="level", values="year"
    )[1.5]
    co = {o: coefficients(a, d, grp, valid, o) for o in ("y", "peak")}
    cell = mon * 10 + n["kind"][:, 0]

    def contrast(F):
        out = np.zeros((77, F.shape[-1]))
        for c in np.unique(cell):
            i = cell == c
            h, f = hot[i], F[i]
            rest = (f * ~h[..., None]).sum(0) / np.maximum((~h).sum(0), 1)[:, None]
            out += ((f - rest) * h[..., None]).sum(0)
        return out

    def without(m):
        now, now_mon, _ = monthly(m, int(level[m]) - 9, int(level[m]) + 10, ij)
        past, past_mon, _ = early(m, ij)
        new = T.copy()
        for s in (6, 7, 8):
            q0, q1 = (
                np.nanquantile(now[now_mon == s], Q, axis=0),
                np.nanquantile(past[past_mon == s], Q, axis=0),
            )
            i = mon == s
            for j in range(77):
                new[i, j] += np.interp(T[i, j], q0[:, j], (q1 - q0)[:, j])
        return contrast(curve(new))

    with ThreadPoolExecutor(4) as pool:
        past = list(pool.map(without, level.index))
    fact = contrast(curve(T))
    rows = []
    for o in co:
        f = np.array(pooled(fact, grp, co[o], hot.sum(0)))
        c = np.array([pooled(x, grp, co[o], hot.sum(0)) for x in past])  # [model, group, draw]
        for g, name in enumerate(GROUPS):
            share = 100 * (1 - c[:, g] / f[g])
            rows.append(
                (
                    o,
                    name,
                    f[g, 0],
                    *ci(f[g, 1:]),
                    np.median(c[:, g, 0]),
                    *ci(c[:, g, 1:].ravel()),
                    np.median(share[:, 0]),
                    *ci(share[:, 1:].ravel()),
                )
            )
    t = pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "group",
            "factual",
            "factual_lo",
            "factual_hi",
            "without_warming",
            "without_lo",
            "without_hi",
            "share",
            "share_lo",
            "share_hi",
        ],
    )
    t.to_csv(HOME / "attribution.csv", index=False)
    print(t.round(1).to_string())


if __name__ == "__main__":
    main()
