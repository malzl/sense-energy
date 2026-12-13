"""Known-effect stress test using source paths from the published CauKer corpus."""

import numpy as np
import pandas as pd
from cauker_hospital import OUT, corpus

# Linear deviations around a warm-day operating point. Demand is in log-percent units.
# Mean across the three equally sized groups is 1.5 log-percent per degree.
TRUTH = np.repeat([0.0, 1.5, 3.0], 16)


def fit(x, y):
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    return np.sum(x * y, axis=0) / np.sum(x * x, axis=0)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    arr = corpus().astype(float)
    arr = arr[arr.std(axis=1) > 0.05]
    arr = (arr - arr.mean(axis=1, keepdims=True)) / arr.std(axis=1, keepdims=True)
    rng = np.random.default_rng(2508)
    rows = []
    for draw in range(100):
        ids = rng.choice(len(arr), 97, replace=False)
        selected = arr[ids]
        starts = rng.integers(512 - 184 + 1, size=(len(ids), 1))
        block = np.take_along_axis(selected, starts + np.arange(184), axis=1).T
        sd = block.std(axis=0)
        # Near-constant crops convey no within-period variation.
        while (sd < 0.03).any():
            bad = sd < 0.03
            idx = rng.choice(len(arr), int(bad.sum()))
            block[:, bad] = arr[idx, :184].T
            sd = block.std(axis=0)
        block = (block - block.mean(axis=0)) / sd
        common = block[:, :1]
        local = block[:, 1:49]
        noise = block[:, 49:]
        for spread in (0.25, 1.0):
            temp = common + spread * local
            for confounding in (0.0, 1.5):
                y = TRUTH * temp + confounding * common + 2 * noise
                # Removing the same date's other-site mean from x and y equals
                # ordinary date demeaning up to the same constant at every site.
                slopes = {
                    "Within site": fit(temp, y),
                    "Within site and date": fit(
                        temp - temp.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
                    ),
                }
                for name, beta in slopes.items():
                    for truth in (0.0, 1.5, 3.0):
                        est = np.mean(beta[truth == TRUTH])
                        rows.append(
                            dict(
                                draw=draw,
                                local_sd=spread,
                                shared_shock=confounding,
                                method=name,
                                truth=truth,
                                estimate=est,
                            )
                        )
    d = pd.DataFrame(rows)
    d["bias"] = d.estimate - d.truth
    d["absolute_error"] = d.bias.abs()
    d.groupby(["local_sd", "shared_shock", "method", "truth"]).agg(
        mean_estimate=("estimate", "mean"),
        mean_bias=("bias", "mean"),
        mae=("absolute_error", "mean"),
        p05=("estimate", lambda x: x.quantile(0.05)),
        p95=("estimate", lambda x: x.quantile(0.95)),
    ).to_csv(OUT / "known_effects.csv")


if __name__ == "__main__":
    run()
