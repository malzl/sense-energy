"""Change of demand on cloudy and on sunny days, with and without 4 deg C more. Models with an irradiance forecast.

dark and bright are the 10th and 90th percentile of irradiance for the month and hour at the site. The four runs
give the effect of sun, of heat and of both together (interaction), by group, season and lead day. The relation in
the readings is estimated with temperature held fixed, on daily means. Sites with solar panels take less from
the grid on sunny days, so a lower demand on sunny days is not a lower use.
"""

import numpy as np
import pandas as pd
from collect import get
from response import ci, curve, fit, frame, within
from scenario_base import FOUR, HALF, HOME, era5, four, panel
from sites import daily

MODELS = ["lightgbm", "timexer", "chronos2", "base", "large"]


def measured(a, grp):
    """% of mean demand per 100 W/m2 of daily mean irradiance, with temperature, site, month and type of day fixed."""
    day, use, kind, T, y = daily(a)
    _, sun, start = era5(a)
    first = (a["utc"][0] - start) // (2 * HALF)
    n = len(day)
    S = sun[first : first + 24 * n].reshape(n, 24, 77).mean(1) / 100
    X, Y, u = T.mean(1), y.mean(1), np.flatnonzero(use)
    code = ((day.year * 100 + day.month) * 10 + kind).to_numpy()
    rows = []
    for season, months in [("summer", (6, 7, 8)), ("winter", (12, 1, 2))]:
        v = u[np.isin(day.month[u], months)]
        for g in range(4):
            j = np.flatnonzero(grp == g)
            x = np.concatenate([S[np.ix_(v, j)].reshape(-1, 1), curve(X[np.ix_(v, j)].ravel())], 1)
            x = np.concatenate(
                [x, X[np.maximum(v - 1, 0)][:, j].reshape(-1, 1)], 1
            )  # the day before
            z = Y[np.ix_(v, j)].ravel().astype(float)
            c = (j[None] * 10**7 + code[v][:, None]).ravel()
            b = np.repeat(v[:, None] // 14, len(j), 1).ravel()
            ok = np.isfinite(z) & np.isfinite(x).all(1)
            c = pd.factorize(c[ok])[0]
            q = within(x[ok], c)
            keep = q.std(0) > 1e-6
            beta, boot = fit(q[:, keep], within(z[ok], c)[:, None], b[ok])
            lo, hi = ci(boot[:, 0, 0])
            rows.append(
                (
                    season,
                    FOUR[g],
                    beta[0, 0],
                    lo,
                    hi,
                    np.nanpercentile(S[v][:, j], 10),
                    np.nanpercentile(S[v][:, j], 90),
                )
            )
    return pd.DataFrame(rows, columns=["season", "group", "slope", "lo", "hi", "p10", "p90"])


def main():
    a = panel()
    grp = four(a)
    m = measured(a, grp)
    m.to_csv(HOME / "irradiance_measured.csv", index=False)
    print(m.round(2).to_string())
    f = frame(a)
    g3 = grp[f["site"]]
    n = len(a["anchors"])
    w = np.random.default_rng(3).multinomial(29, np.ones(29) / 29, 1000)
    rows = []
    for model in MODELS:
        z = {
            v: get(a, model, "solar", v) for v in ("dark", "bright", "p4dark", "p4bright", "issued")
        }
        if any(v is None for v in z.values()):
            print("waiting for", model)
            continue
        for o in ("mean", "peak"):
            q = {k: v[o] for k, v in z.items()}
            effects = {
                "sun": q["bright"] - q["dark"], "sun with +4 deg C": q["p4bright"] - q["p4dark"],
                "heat, cloudy": q["p4dark"] - q["dark"], "heat, sunny": q["p4bright"] - q["bright"],
                "interaction": q["p4bright"] - q["p4dark"] - q["bright"] + q["dark"],
            }  # fmt: skip
            for effect, v in effects.items():
                for season, months in [("summer", (6, 7, 8)), ("winter", (12, 1, 2))]:
                    for g in range(4):
                        for lead in range(8):
                            ok = (
                                np.isfinite(v)
                                & np.isin(f["month"], months)
                                & (g3 == g)
                                & ((f["lead"] == lead - 1) | (lead == 0))
                            )
                            if ok.sum() < 5:
                                continue
                            k = np.bincount(f["block"][ok], minlength=29)
                            t = np.bincount(f["block"][ok], v[ok], 29)
                            boot = (w @ t) / np.maximum(w @ k, 1)
                            rows.append(
                                (
                                    model,
                                    o,
                                    effect,
                                    season,
                                    FOUR[g],
                                    lead,
                                    t.sum() / k.sum(),
                                    *ci(boot[w @ k > 0]),
                                )
                            )
    t = pd.DataFrame(
        rows,
        columns=["model", "outcome", "effect", "season", "group", "lead", "change", "lo", "hi"],
    )
    t.to_csv(HOME / "irradiance.csv", index=False)
    s = t[t.outcome.eq("mean") & t.lead.eq(0)]
    s = s.assign(
        v=[f"{c:+.1f} [{l:+.1f},{h:+.1f}]" for c, l, h in zip(s.change, s.lo, s.hi, strict=False)]  # noqa: E741
    )  # noqa: E741
    print(s.pivot(index=["season", "effect", "group"], columns="model", values="v").to_string())
    assert n


if __name__ == "__main__":
    main()
