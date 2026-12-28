"""Estimate how much the chosen model depends on the time scale of the inputs.

Use the first half of each series of non-overlapping forecast windows to choose
one common representation for a model and dataset, then evaluate the remainder.
"""

import numpy as np
import pandas as pd
from common import OUT


def choose(x, source):
    a = x.pivot(index="window", columns=["model", "factor"], values="loss").sort_index()
    assert a.shape[1] == 8 and len(a) in (10, 20)
    np.testing.assert_array_equal(a.index, np.arange(len(a)))
    assert np.isfinite(a.to_numpy()).all()
    cut = len(a) // 2
    train = a.iloc[:cut].sum()
    test = a.iloc[cut:].sum()
    result = []
    for model in ["timesfm-2.5", "timesfm-3"]:
        chosen = train[model].idxmin()
        vals = test[model]
        data = dict(
            source=source,
            model=model,
            first_n=cut,
            last_n=cut,
            chosen=chosen,
            gain=100 * (1 - vals[chosen] / vals[1]),
            vs_three=100 * (1 - vals[chosen] / vals[3]),
            factor_three_gain=100 * (1 - vals[3] / vals[1]),
            hindsight_min=vals.idxmin(),
            best_possible_gain=100 * (1 - vals.min() / vals[1]),
        )
        assert data["gain"] <= data["best_possible_gain"] + 1e-8
        result.append(data)
    for mode, c in [
        ("direct", (1, 1)),
        ("three", (3, 3)),
        ("chosen", tuple(z["chosen"] for z in result)),
    ]:
        ratio = test["timesfm-2.5"][c[0]] / test["timesfm-3"][c[1]]
        for row in result:
            row[mode + "_2.5_vs_3"] = 100 * (1 - ratio)
    return result


if __name__ == "__main__":
    p = pd.read_csv(OUT / "proenfo_losses.csv")
    kdd = pd.read_csv(OUT / "kdd_factors_window.csv")
    assert len(p) == 5700 and len(kdd) == 80
    w = kdd.pivot(index="window", columns=["model", "factor"], values="count_coarse")
    assert (w.min(axis=1) == w.max(axis=1)).all()
    out = []
    for source, g in p[p.factor != 0].groupby("source"):
        x = g.groupby(["issue", "model", "factor"]).crps.sum().reset_index()
        out.extend(choose(x.rename(columns={"issue": "window", "crps": "loss"}), source))
    out.extend(choose(kdd.rename(columns={"crps_sum": "loss"}), "kdd_16"))
    z = pd.DataFrame(out)
    z.to_csv(OUT / "prior_windows.csv", index=False)
    print(z.round(2).to_string(index=False))
