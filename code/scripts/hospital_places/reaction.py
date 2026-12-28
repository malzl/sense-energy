"""Is the reaction of a metered site to heat or cold like that of its neighbours or of its trust? 77 sites, 18 trusts.

Slopes of daily demand (% of the site mean per deg C above 16 and below 12 deg C), not shrunken, with their standard errors
as known measurement error. Controls: service and CHP. Same three designs as kriging_skill.py; whole trusts and 50 km
squares are left out one at a time. P values of the spatial and the trust part from 199 simulations without that part.
Repeated for the readings before and from February 2025. Exploratory: 18 trusts can show only strong patterns.
"""

import sys

import numpy as np
import pandas as pd
from base import OUT, ROOT, interval, metric, trust_weights
from gp import crps, fit, logscore, predict

sys.path.insert(0, str(ROOT / "code/scripts/hospital_extremes"))

MODELS = dict(none=(), trust=("trust",), space=("space",), both=("trust", "space"))


def main():
    from grid import load
    from sites import slopes

    a = load("main")
    day = pd.DatetimeIndex(a["wall"][::48])
    cut = int(day.get_loc(pd.Timestamp("2025-02-01")))
    xy = metric(*a["coords"][:77].T)
    X0 = np.c_[
        np.ones(77), a["service"][:77] == 0, a["service"][:77] == 1, a["chp"][:77] > 0
    ].astype(float)
    X0[:, 1:] -= X0[:, 1:].mean(0)
    trust0, rng = a["trust"][:77], np.random.default_rng(20261227)
    variance, skill = [], []
    for period, args in dict(all=(0, None), first=(0, cut), second=(cut, None)).items():
        s = slopes(a, *args)
        for part in ("heat", "cold"):
            y, se = s[part].to_numpy(float), s[part + "_se"].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
            y, se, X, c, trust = y[ok], se[ok], X0[ok], xy[ok], pd.factorize(trust0[ok])[0]
            X = X[:, np.r_[True, X[:, 1:].std(0) > 0]]
            m = {k: fit(y, X, c, trust, u, error=se) for k, u in MODELS.items()}
            p = m["both"]["params"]
            total = p["trust"] + p["space"] + p["noise"]
            row = dict(
                period=period,
                part=part,
                sites=len(y),
                trusts=trust.max() + 1,
                sd_between_sites=np.sqrt(total),
                error_sd_median=np.median(se),
                trust_pct=100 * p["trust"] / total,
                space_pct=100 * p["space"] / total,
                range_km=3 * p["range"],
            )
            for small, large, name in (("none", "space", "space"), ("none", "trust", "trust")):
                lr = 2 * (m[large]["loglik"] - m[small]["loglik"])
                q, null = m[small]["params"], []
                for _ in range(199):
                    z = X @ m[small]["beta"] + rng.normal(size=len(y)) * np.sqrt(q["noise"] + se**2)
                    null.append(
                        2
                        * (
                            fit(
                                z,
                                X,
                                c,
                                trust,
                                MODELS[large],
                                error=se,
                                start=m[large]["params"],
                                maxiter=20,
                            )["loglik"]
                            - fit(z, X, c, trust, (), error=se, maxiter=20)["loglik"]
                        )
                    )
                row |= {f"lr_{name}": lr, f"p_{name}": (1 + sum(v >= lr for v in null)) / 200}
            variance.append(row)
            square = pd.factorize(
                pd.Series(np.floor(c[:, 0] / 50) * 1000 + np.floor(c[:, 1] / 50))
            )[0]
            for design in ("trusts", "blocks", "sites"):
                unit = {"trusts": trust, "blocks": square, "sites": np.arange(len(y))}[design]
                got = {k: np.empty((len(y), 2)) for k in ("controls", "space", "trust")}
                for g in np.unique(unit):
                    b = unit == g
                    o = ~b & ~np.isin(trust, np.unique(trust[b])) if design == "blocks" else ~b
                    keep = np.r_[True, X[o][:, 1:].std(0) > 0]
                    for k, u in (("controls", ()), ("space", ("space",)), ("trust", ("trust",))):
                        f = fit(
                            y[o],
                            X[o][:, keep],
                            c[o],
                            trust[o],
                            u,
                            error=se[o],
                            start=m["both"]["params"],
                            maxiter=30,
                        )
                        got[k][b] = np.stack(
                            predict(f, X[b][:, keep], c[b], trust[b], error=se[b]), 1
                        )
                W = trust_weights(trust)
                base = got["controls"]
                for k, v in got.items():
                    if k == "trust" and design != "sites":
                        continue
                    r = dict(
                        period=period,
                        part=part,
                        design=design,
                        model=k,
                        sites=len(y),
                        trusts=trust.max() + 1,
                    )
                    for name, f in (
                        ("crps", crps),
                        ("log", logscore),
                        ("square", lambda y, m, s: (y - m) ** 2),
                    ):
                        A, B = W @ f(y, *v.T), W @ f(y, *base.T)
                        q = interval((B - A) / W.sum(1) if name == "log" else 100 * (1 - A / B))
                        r |= {
                            f"{name}_gain": q["estimate"],
                            f"{name}_lo95": q["lo95"],
                            f"{name}_hi95": q["hi95"],
                        }
                    r["cover90"] = 100 * (np.abs(y - v[:, 0]) < 1.6449 * np.sqrt(v[:, 1])).mean()
                    skill.append(r)
        print(period, flush=True)
    v, s = pd.DataFrame(variance), pd.DataFrame(skill)
    v.to_csv(OUT / "reaction_variance.csv", index=False, float_format="%.4g")
    s.to_csv(OUT / "reaction_skill.csv", index=False, float_format="%.4g")
    print(v.round(3).to_string(), s.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    main()
