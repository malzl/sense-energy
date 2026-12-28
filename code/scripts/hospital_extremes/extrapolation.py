"""How does each model continue the relation between temperature and demand beyond the temperatures of the estimation period?

All finished scenario runs together give one curve for each model. x = temperature of the day minus the highest (heat) or lowest
(cold) daily temperature of the site in the estimation period, so 0 is the edge of the known range. The curve R is piecewise linear
(knots every 4 deg C, R(0) = 0). It is fitted to change = R(x scenario) - R(x issued) for the same model, issue and site; the other
weather variables change with the temperature. For readings: demand = R(x realised) + mean of the
same site, month and kind of day, for all years and for the test period; the usual forecasts of the test period are treated in the same way. Without acute hospitals with CHP. Intervals: exponential weights on fortnights; none for a knot whose
days come from fewer than four fortnights. Exploratory, 28 December 2026.

    python extrapolation.py        writes extrapolation.csv
"""

import numpy as np
import pandas as pd
from outside_range import frame, observed, panel, weather, weights, windows
from rich_results import FEWEST, MODELS, get
from scenario_base import HOME

SIDES = {
    "heat": dict(
        sign=1,
        months=(6, 7, 8),
        runs=("s2022", "s2026", "g2", "g3", "g4", "s2026g2", "s2026g4"),
        knots=np.arange(-12, 13, 4.0),
    ),
    "cold": dict(
        sign=-1,
        months=(11, 12, 1, 2, 3),
        runs=("w2010", "c2018", "w2010g2", "w2010g4", "g2", "g3", "g4"),
        knots=np.arange(-12, 9, 4.0),
    ),
}


def basis(x, knots):
    """Linear interpolation weights of each knot, without the knot at 0."""
    i = np.clip(np.searchsorted(knots, x) - 1, 0, len(knots) - 2)
    w = np.clip((x - knots[i]) / (knots[i + 1] - knots[i]), 0, 1)
    B = np.zeros((len(x), len(knots)))
    B[np.arange(len(x)), i], B[np.arange(len(x)), i + 1] = 1 - w, w
    return np.delete(B, np.flatnonzero(knots == 0), 1)


def fit(B, v, block, w):
    """Least squares with weights on fortnights: estimate and draws."""
    n, k = w.shape[1], B.shape[1]
    A, c = np.zeros((n, k, k)), np.zeros((n, k))
    for b in np.unique(block):
        m = block == b
        A[b], c[b] = B[m].T @ B[m], B[m].T @ v[m]
    u = np.vstack([np.ones(n), w])
    return np.linalg.solve(
        np.einsum("db,bij->dij", u, A) + 1e-6 * np.eye(k), np.einsum("db,bi->di", u, c)[..., None]
    )[..., 0]


def main():
    a, w, rows = panel(), weights(), []
    f, s = frame(a), a["split"]
    clock = np.arange(int(s[0]), int(s[1]) - 336)
    known = windows(
        {**a, "anchors": clock[a["slot"][clock] == a["slot"][a["anchors"][0]]]},
        weather("issued")["temp"],
    )
    edge = {"heat": np.nanmax(known, (0, 2)), "cold": np.nanmin(known, (0, 2))}
    pick = ~((np.asarray(a["service"]) == 0) & (np.asarray(a["chp"]) > 0))[None, :, None]
    every = np.arange(int(s[0]), int(s[-1]) - 336)
    a2 = {**a, "anchors": every[a["slot"][every] == a["slot"][a["anchors"][0]]]}
    f2, w2 = frame(a2), weights(blocks=len(a2["anchors"]) // 14 + 1)
    y2, Tr2 = observed(a2)[0], windows(a2, weather("realised")["temp"])
    T0, Tr, y = (
        windows(a, weather("issued")["temp"]),
        windows(a, weather("realised")["temp"]),
        observed(a),
    )
    for side, o in SIDES.items():

        def rel(T):
            return o["sign"] * (T - edge[side][None, :, None])  # noqa: B023

        season, knots = np.isin(f["month"], o["months"]) & pick, o["knots"]
        T = {n: windows(a, weather(n)["temp"]) for n in o["runs"]}
        got = {m: (get(a, m, "issued"), {n: get(a, m, n) for n in o["runs"]}) for m in MODELS}

        def add(source, outcome, B, v, block, x, n_obs, w=w):
            r = fit(B, v, block, w)
            r = np.insert(r, np.flatnonzero(knots == 0)[0], 0, 1)  # noqa: B023
            lo, hi = np.percentile(r[1:], [2.5, 97.5], 0)
            for i, k in enumerate(knots):  # noqa: B023
                near = np.abs(x - k) < 2 if k < knots[-1] else x > k - 2  # noqa: B023
                few = np.unique(block[near]).size < FEWEST
                rows.append(
                    (
                        side,  # noqa: B023
                        source,
                        outcome,
                        k,
                        r[0, i] if near.sum() >= 20 else np.nan,
                        np.nan if few else lo[i],
                        np.nan if few else hi[i],
                        near.sum(),
                        np.unique(block[near]).size,
                    )
                )  # noqa: B023
            j = np.flatnonzero(knots == 0)[0]  # noqa: B023
            for label, u, d in (("slope inside", j, j - 1), ("slope outside", j + 1, j)):
                q = (r[:, u] - r[:, d]) / 4
                few = np.unique(block[x > (1 if label.endswith("outside") else -4)]).size < FEWEST
                rows.append(
                    (
                        side,  # noqa: B023
                        source,
                        f"{outcome}, {label}",
                        np.nan,
                        q[0],
                        *((np.nan, np.nan) if few else np.percentile(q[1:], [2.5, 97.5])),
                        n_obs,
                        np.nan,
                    )
                )  # noqa: B023

        for m, (z0, zs) in got.items():
            for outcome, key in (
                ("median", "mean"),
                ("90% quantile", "high"),
                ("10% quantile", "low"),
            ):
                X, V, D, B1 = [], [], [], []
                for n, z in zs.items():
                    if z is None:
                        continue
                    v = z[key] - z0[key]
                    k = season & np.isfinite(v + T[n])
                    X.append(rel(T[n])[k]), V.append(v[k]), D.append(f["block"][k])
                    B1.append(basis(rel(T[n])[k], knots) - basis(rel(T0)[k], knots))
                X, V, D = np.concatenate(X), np.concatenate(V), np.concatenate(D)
                add(m, outcome, np.concatenate(B1), V, D, X, len(V))
        # The same regression for readings of all years, readings of the test period, and the usual forecasts for the first day ahead.
        sets = {
            "readings, all years": (a2, f2, w2, y2, Tr2),
            "readings, test period": (a, f, w, y[0], Tr),
        }
        sets |= {
            f"{m}, usual forecasts": (a, f, w, np.where(np.isfinite(y[0]), z0["mean"], np.nan), Tr)
            for m, (z0, _) in got.items()
            if np.isfinite(z0["mean"]).any((1, 2)).all()
        }
        for source, (_, F, W, v, T1) in sets.items():
            k = (
                np.isin(F["month"], o["months"])
                & pick
                & F["use"]
                & np.isfinite(v + T1)
                & (F["lead"] == 0)
            )
            x, B, cell = (
                rel(T1)[k],
                basis(rel(T1)[k], knots),
                pd.factorize((F["site"] * 10_000_000 + F["code"])[k])[0],
            )
            n = np.bincount(cell)[cell]

            def dem(q):
                return q - np.bincount(cell, q)[cell] / n  # noqa: B023

            B = np.stack([dem(B[:, i]) for i in range(B.shape[1])], 1)
            add(source, "median", B, dem(v[k].astype(float)), F["block"][k], x, k.sum(), W)
    t = pd.DataFrame(
        rows,
        columns=[
            "side",
            "source",
            "outcome",
            "beyond",
            "change",
            "lo",
            "hi",
            "site_days",
            "fortnights",
        ],
    )
    t.to_csv(HOME / "extrapolation.csv", index=False)
    pd.set_option("display.width", 250)
    q = t[t.beyond.notna()]
    print(
        q[q.outcome.eq("median")]
        .pivot_table(index=["side", "source"], columns="beyond", values="change", sort=False)
        .round(1)
        .to_string()
    )
    print(q[q.outcome.eq("90% quantile") & q.source.eq("large")].round(1).to_string())
    print(q[q.source.str.startswith("readings, all")].round(1).to_string())
    print(t[t.outcome.str.startswith("median, ")].round(2).to_string())


if __name__ == "__main__":
    main()
