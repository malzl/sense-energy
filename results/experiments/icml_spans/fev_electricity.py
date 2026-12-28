"""Check the influence of countries and forecast dates on the ENTSO-E comparison."""

import os

os.environ["SPANS_SLOTS"] = "96"

import numpy as np
import pandas as pd
from data import OUT, load
from peak_spans import STEP, gap
from score import K, integral, wins


def evaluate():
    task = "fev_entsoe_15T"
    y = load(task, "test", "y")
    paths = load(task, "test", "daily")
    assert paths.shape == (120, 28, 96)
    native = pd.read_csv(OUT / (task + "_marginals.csv"))
    target = {
        k: np.minimum(gap(y, k)[:, None, :] / (STEP * np.arange(1, 5)[None, :, None]), 1) for k in K
    }

    def benefit(data):
        p = {}
        for k in K:
            g = gap(data, k)
            p[k] = np.stack([np.clip(g / STEP - i, 0, 1).mean(1) for i in range(4)], axis=1)
        v = integral(p)
        out = np.stack([100 * wins(v[k][:, i], target[k][:, i]) for k in K for i in (0, 1, 3)])
        return out.mean(0).reshape(6, 20)

    whole = benefit(paths)
    draws = np.stack([benefit(np.random.default_rng(s).permuted(paths, axis=1)) for s in range(10)])
    np.testing.assert_allclose(
        whole.mean(), native[native.method == "history"].nine.item(), atol=1e-10
    )
    np.testing.assert_allclose(
        draws.mean((1, 2)), native[native.method == "permuted"].nine, atol=1e-10
    )
    delta = whole - draws.mean(0)
    out = []
    for group, d in [("country", delta), ("date", delta.T)]:
        for i in range(len(d)):
            out.append(
                dict(group=group, index=i, mean=d[i].mean(), omit=np.delete(d, i, axis=0).mean())
            )
    table = pd.DataFrame(out)
    table.to_csv(OUT / "fev_electricity_influence.csv", index=False)
    print("country differences", delta.mean(1).round(5))
    print("number of positive dates", int((delta.mean(0) > 0).sum()))
    print(table.groupby("group").omit.agg(["min", "max"]))


if __name__ == "__main__":
    evaluate()
