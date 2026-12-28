"""Evaluate the per-time price relaxation on the same initial panel."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from certificate import lower, objective, pairwise, prices
from run import exact, hospital, public, quantiles


def solve(g):
    x = g["path"]
    q = quantiles(g["q"][g["subset"]], x.shape[1])[:, :, : x.shape[-1]]
    one = exact(x, q)
    two = pairwise(x, one, sweeps=2)
    a = objective(x, one)
    b = objective(x, two)
    bound = prices(x, q, sweeps=12)
    fast = lower(x, q, two)[64]
    assert np.all(bound <= b[:, None] + 1.0e-7 * np.maximum(1, b[:, None]))
    result = {}
    for k in [1, 4, 12]:
        result[f"price{k}"] = 100 * (b - bound[:, k - 1]) / b
    best = np.maximum(fast, bound[:, -1])
    result["before"] = 100 * (a - best) / a
    result["after"] = 100 * (b - best) / b
    result["dominates"] = bound[:, -1] > fast
    return pd.DataFrame(result)


def main():
    report = []
    for src in [public, hospital]:
        t = time.monotonic()
        values = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, df in enumerate(pool.map(solve, src())):
                values.append(df)
                if i % 10 == 0:
                    print(src.__name__, i, round(time.monotonic() - t, 2), flush=True)
        a = pd.concat(values)
        row = dict(dataset=src.__name__, cases=len(a), beats_fast=int(a.dominates.sum()))
        for key in ["price1", "price4", "price12", "before", "after"]:
            row[key + "_median"] = a[key].median()
            row[key + "_p90"] = a[key].quantile(0.90)
        report.append(row)
        print(row, flush=True)
        pd.DataFrame(report).to_csv(
            Path(__file__).with_name("tightening.csv"), index=False, float_format="%.7f"
        )


if __name__ == "__main__":
    main()
