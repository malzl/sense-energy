"""Aggregate model comparisons on the exact historical model-selection cases."""

from itertools import combinations

import numpy as np
import pandas as pd
from common import CONFIGS, ORIGINS, OUT, ROOT, cases
from experiments import boot, panel

MODELS = [
    "seasonal_naive",
    "seasonal_calibrated",
    "lear",
    "lightgbm",
    "bolt-tiny",
    "bolt-mini",
    "chronos2",
    "chronos3-base",
    "chronos3-large",
    "timestral-209m",
    "timesfm-2.5",
    "timesfm-3",
]


def reports(source):
    d = cases(source)
    dates, y, g, active, first = panel(source)
    day, j, groups = d["day"], d["j"], d["groups"]
    assert np.array_equal(d["x"][:, -48:], y[day, j].astype("f"))
    assert np.array_equal(g[j], groups)
    assert np.array_equal(d["scale"], np.nanmean(y[: dates.get_loc(first) - 1], axis=(0, 2))[j])
    with np.errstate(invalid="ignore"):
        counts = np.isfinite(d["x"][:, :336]).sum(1)
    info = dict(
        source=source,
        start=dates[day].min(),
        stop=dates[day].max(),
        cases=len(j),
        series=len(np.unique(j)),
        groups=len(np.unique(groups)),
        days=len(np.unique(day)),
        before_nov27=int((dates[day] < pd.Timestamp("2024-11-27")).sum()),
        missing=int((counts < 336).sum()),
    )
    model_selection = pd.read_csv(
        ROOT / f"results/experiments/icml_2027/model_selection/{source}.csv"
    )
    old = model_selection.query(
        "seed=='mean' and method=='frozen' and dose==1 and arm=='exact_early'"
    ).set_index("origin")
    vals = np.stack([np.load(OUT / (m + ".npz"))[source] for m in MODELS], axis=-1)
    rows = []
    pairs = []
    for h, key in enumerate(ORIGINS):
        v = vals[:, h]
        for kind, index in [
            ("all", np.ones(len(day), bool)),
            ("complete_history", counts == 336),
            ("post_release", dates[day] >= pd.Timestamp("2024-11-27")),
        ]:
            if not index.any():
                continue
            si = np.unique(j[index], return_inverse=True)[1]
            site, b = boot(v[index], day[index], si, groups[index], draws=3999, seed=6379)
            x = site.mean(0)
            lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
            if kind == "all":
                k = MODELS.index("bolt-tiny")
                np.testing.assert_allclose(
                    [x[k], lo[k], hi[k]],
                    old.loc[key, ["mean", "low", "high"]].astype(float),
                    atol=1e-8,
                )
            for i, m in enumerate(MODELS):
                rows.append(
                    dict(
                        source=source,
                        origin=key,
                        subset=kind,
                        model=m,
                        cases=index.sum(),
                        series=len(site),
                        crps=100 * x[i],
                        low=100 * lo[i],
                        high=100 * hi[i],
                        median_site=100 * np.median(site[:, i]),
                        skill_seasonal=100 * (1 - x[i] / x[0]),
                        skill_lightgbm=100 * (1 - x[i] / x[3]),
                    )
                )
            for a, c in combinations(range(len(MODELS)), 2):
                change = 100 * (1 - b[:, a] / b[:, c])
                low, u = np.percentile(change, [2.5, 97.5])
                s = site[:, a] - site[:, c]
                loo = site.sum(0) - site
                eff = 100 * (1 - loo[:, a] / loo[:, c])
                pairs.append(
                    dict(
                        source=source,
                        origin=key,
                        subset=kind,
                        model=MODELS[a],
                        reference=MODELS[c],
                        skill=100 * (1 - x[a] / x[c]),
                        lo=low,
                        hi=u,
                        wins=(s < 0).sum(),
                        n=len(s),
                        lowest_loo=eff.min(),
                        highest_loo=eff.max(),
                    )
                )
    return info, rows, pairs


def main():
    out = [reports(s) for s in CONFIGS]
    info = pd.DataFrame([x[0] for x in out])
    overall = pd.DataFrame([a for x in out for a in x[1]])
    compare = pd.DataFrame([a for x in out for a in x[2]])
    info.to_csv(OUT / "cases.csv", index=False)
    overall.to_csv(OUT / "electricity.csv", index=False)
    compare.to_csv(OUT / "electricity_pairs.csv", index=False)
    x = compare[compare["subset"] == "all"].pivot(
        index=["origin", "model", "reference"], columns="source", values=["skill", "lo", "hi"]
    )
    x["flip"] = x[("skill", "sense")] * x[("skill", "uci")] < 0
    x["separate"] = (x[("lo", "sense")] > 0) & (x[("hi", "uci")] < 0) | (x[("lo", "uci")] > 0) & (
        x[("hi", "sense")] < 0
    )
    x.to_csv(OUT / "electricity_flips.csv")
    print(info.to_string(index=False))
    print(
        overall.query('subset=="all"')
        .pivot(index="model", columns=["source", "origin"], values="crps")
        .round(3)
    )
    print(x.loc[x["separate"]].round(2).head(20))


if __name__ == "__main__":
    main()
