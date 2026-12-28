"""Model ordering under alternative representations of a fixed observed history."""

import argparse
import time

import numpy as np
import pandas as pd
from common import OUT


def summaries(x, source, metric):
    # Each row represents one window. For wind, missing targets use the same
    # mask for all methods, so both sides of any ratio have a common divisor.
    a = x.pivot(index="window", columns=["model", "factor"], values="value").sort_index()
    orig = a.to_numpy()
    assert np.isfinite(orig).all() and (orig > 0).all() and len(a) % 2 == 0
    assert a.shape[1] == 8
    rng = np.random.default_rng(11611)
    u = np.arange(len(a))
    w = np.concatenate(
        [
            np.ones((1, len(u))),
            rng.exponential(size=(9999, len(u) // 2)).repeat(2, axis=1),
            (u[:, None] != u[None, :]).astype(float),
            np.eye(len(u)),
        ]
    )
    values = pd.DataFrame(w @ orig, columns=a.columns)
    old = values["timesfm-2.5"]
    new = values["timesfm-3"]
    old_vs_new = old / new

    def selectivity(v):
        return v[3] / np.sqrt(v[2] * v[4])

    terms = {
        "2.5 vs 3 on unaltered history": old_vs_new[1],
        "2.5 vs 3 at factor 3": old_vs_new[3],
        "change in 2.5 to 3 ratio": old_vs_new[3] / old_vs_new[1],
        "2.5 at 3 vs geometric mean at 2 and 4": selectivity(old),
        "3 at 3 vs geometric mean at 2 and 4": selectivity(new),
        "relative change at 3 vs 2 and 4": selectivity(old_vs_new),
    }
    rows = []
    for key, v in terms.items():
        reduction = 100 * (1 - v)
        loo = reduction.iloc[10000 : 10000 + len(u)]
        low, high = np.quantile(reduction.iloc[1:10000], [0.025, 0.975])
        rows.append(
            dict(
                source=source,
                metric=metric,
                comparison=key,
                reduction=reduction.iloc[0],
                low=low,
                high=high,
                loo_min=loo.min(),
                loo_max=loo.max(),
                windows=len(u),
                favourable=(reduction.iloc[-len(u) :] > 0).sum(),
            )
        )
    return rows


def results():
    p = pd.read_csv(OUT / "proenfo_losses.csv")
    assert len(p) == 570 * 5 * 2
    out = []
    for source, g in p[p.factor != 0].groupby("source"):
        for metric in ["crps", "scaled_crps", "mae"]:
            x = g.groupby(["issue", "model", "factor"])[metric].mean().reset_index()
            out.extend(
                summaries(x.rename(columns={"issue": "window", metric: "value"}), source, metric)
            )
    kdd = pd.read_csv(OUT / "kdd_factors_window.csv")
    assert len(kdd) == 80
    counts = kdd.pivot(index="window", columns=["model", "factor"], values="count_coarse")
    assert (counts.min(axis=1) == counts.max(axis=1)).all()
    out.extend(summaries(kdd.rename(columns={"crps_sum": "value"}), "kdd_16", "crps"))
    z = pd.DataFrame(out)
    z.to_csv(OUT / "frequency.csv", index=False)
    print(z[z.metric == "crps"].round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=5)
    limit = time.monotonic() + p.parse_args().wait
    for name, n in [("proenfo_losses", 5700), ("kdd_factors_window", 80)]:
        path = OUT / (name + ".csv")
        while not path.exists() or len(pd.read_csv(path)) < n:
            if time.monotonic() > limit:
                raise TimeoutError(name)
            time.sleep(5)
    results()
